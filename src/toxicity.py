"""Online microstructure toxicity, anti-spoofing, and adverse-selection estimators."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

from .types import BookSnapshot, Side, Trade


@dataclass(frozen=True, slots=True)
class ToxicitySignals:
    """Causal microstructure risk signals computed strictly from observable market data."""

    vpin: float
    signed_flow_imbalance: float
    spoof_score_bid: float
    spoof_score_ask: float
    clean_book_imbalance: float
    sigma: float
    jump_zscore: float
    adverse_selection_bid: float
    adverse_selection_ask: float
    composite_toxicity: float


@dataclass(slots=True)
class _PendingMarkout:
    eval_step: int
    side: Side
    fill_price: float
    qty: int


class ToxicityEstimator:
    """Real-time O(1)-amortized order-flow toxicity and adverse-selection tracker."""

    def __init__(
        self,
        agent_id: str,
        bucket_volume: int = 40,
        n_vpin_buckets: int = 16,
        markout_horizon: int = 3,
        initial_sigma: float = 0.05,
    ) -> None:
        self.agent_id = agent_id
        self.bucket_volume = max(1, bucket_volume)
        self.n_vpin_buckets = max(2, n_vpin_buckets)
        self.markout_horizon = max(1, markout_horizon)

        # VPIN rolling buckets
        self._vpin_buckets: Deque[Tuple[int, int]] = deque(maxlen=self.n_vpin_buckets)
        self._cur_buy_vol: int = 0
        self._cur_sell_vol: int = 0
        self._vpin: float = 0.0
        self._signed_vpin: float = 0.0

        # EWMA Trade Flow Imbalance
        self._tfi_ewma: float = 0.0

        # Volatility & Jump detection
        self._prev_mid: float | None = None
        self._var_fast: float = initial_sigma * initial_sigma
        self._var_slow: float = initial_sigma * initial_sigma
        self._last_jump_z: float = 0.0

        # Anti-spoofing cancel-vs-fill telemetry
        self._cancel_ema_bid: float = 0.0
        self._cancel_ema_ask: float = 0.0
        self._fill_ema: float = 1.0
        self._spoof_bid: float = 0.0
        self._spoof_ask: float = 0.0

        # Post-fill markout tracking for adverse selection (strictly causal)
        self._pending_markouts: Deque[_PendingMarkout] = deque()
        self._adverse_bid_ewma: float = 0.0
        self._adverse_ask_ewma: float = 0.0

    def update(
        self,
        snapshot: BookSnapshot,
        step_cancel_qty_bid: int = 0,
        step_cancel_qty_ask: int = 0,
    ) -> ToxicitySignals:
        """Update all microstructure signals for the current tick snapshot."""
        mid = snapshot.mid_price
        if not math.isfinite(mid) or mid <= 0.0:
            mid = 100.0

        # 1. Realized volatility & jump-shock z-score
        if self._prev_mid is not None and self._prev_mid > 0.0:
            ret = mid - self._prev_mid
            sq = ret * ret
            self._var_fast = 0.25 * sq + 0.75 * self._var_fast
            self._var_slow = 0.04 * sq + 0.96 * self._var_slow
            slow_std = math.sqrt(max(self._var_slow, 1e-8))
            self._last_jump_z = min(10.0, abs(ret) / slow_std)
        self._prev_mid = mid
        sigma = math.sqrt(max(self._var_fast, 1e-8))

        # 2. Evaluate matured post-fill markouts for our own maker fills
        while self._pending_markouts and self._pending_markouts[0].eval_step <= snapshot.step:
            pm = self._pending_markouts.popleft()
            # Signed edge: positive = profitable post-fill drift; negative = sniped / toxic
            signed_edge = pm.side * (mid - pm.fill_price)
            adverse_cost = max(0.0, -signed_edge)
            if pm.side is Side.BUY:
                self._adverse_bid_ewma = 0.30 * adverse_cost + 0.70 * self._adverse_bid_ewma
            else:
                self._adverse_ask_ewma = 0.30 * adverse_cost + 0.70 * self._adverse_ask_ewma

        # 3. Process public trades for VPIN, TFI, and new maker-fill markout registrations
        step_buy_vol = 0
        step_sell_vol = 0
        step_total_vol = 0
        for trade in snapshot.recent_trades:
            self._ingest_trade_for_vpin(trade)
            step_total_vol += trade.qty
            if trade.aggressor_side is Side.BUY:
                step_buy_vol += trade.qty
            else:
                step_sell_vol += trade.qty

            if trade.maker_agent_id == self.agent_id:
                maker_side = trade.aggressor_side.opposite
                self._pending_markouts.append(
                    _PendingMarkout(
                        eval_step=snapshot.step + self.markout_horizon,
                        side=maker_side,
                        fill_price=trade.price,
                        qty=trade.qty,
                    )
                )

        if step_total_vol > 0:
            raw_tfi = (step_buy_vol - step_sell_vol) / step_total_vol
            self._tfi_ewma = 0.35 * raw_tfi + 0.65 * self._tfi_ewma
        else:
            self._tfi_ewma *= 0.92

        # 4. Anti-spoofing cancel-to-fill ratio & spoof-discounted book imbalance
        self._cancel_ema_bid = 0.25 * step_cancel_qty_bid + 0.75 * self._cancel_ema_bid
        self._cancel_ema_ask = 0.25 * step_cancel_qty_ask + 0.75 * self._cancel_ema_ask
        self._fill_ema = 0.20 * max(1, step_total_vol) + 0.80 * self._fill_ema

        bid_cancel_ratio = self._cancel_ema_bid / max(1.0, self._fill_ema)
        ask_cancel_ratio = self._cancel_ema_ask / max(1.0, self._fill_ema)
        # Normal MM cancel/replace is ~1-2x fill volume; >3.5x signals layering/spoofing
        self._spoof_bid = min(1.0, max(0.0, (bid_cancel_ratio - 3.0) / 8.0))
        self._spoof_ask = min(1.0, max(0.0, (ask_cancel_ratio - 3.0) / 8.0))

        clean_obi = self._compute_clean_obi(snapshot, self._spoof_bid, self._spoof_ask)

        # Blend VPIN, trade flow magnitude, jump shock, and realized adverse selection
        norm_adv = min(
            1.0,
            (self._adverse_bid_ewma + self._adverse_ask_ewma) / max(snapshot.tick_size * 4.0, 1e-6),
        )
        jump_term = min(1.0, max(0.0, (self._last_jump_z - 1.5) / 4.0))
        composite = min(
            1.0,
            0.40 * self._vpin + 0.25 * abs(self._tfi_ewma) + 0.20 * norm_adv + 0.15 * jump_term,
        )

        signed_imbalance = max(-1.0, min(1.0, 0.55 * self._signed_vpin + 0.45 * self._tfi_ewma))

        return ToxicitySignals(
            vpin=self._vpin,
            signed_flow_imbalance=signed_imbalance,
            spoof_score_bid=self._spoof_bid,
            spoof_score_ask=self._spoof_ask,
            clean_book_imbalance=clean_obi,
            sigma=sigma,
            jump_zscore=self._last_jump_z,
            adverse_selection_bid=self._adverse_bid_ewma,
            adverse_selection_ask=self._adverse_ask_ewma,
            composite_toxicity=composite,
        )

    def _ingest_trade_for_vpin(self, trade: Trade) -> None:
        rem = trade.qty
        while rem > 0:
            cur_total = self._cur_buy_vol + self._cur_sell_vol
            space = self.bucket_volume - cur_total
            take = min(rem, space)
            if trade.aggressor_side is Side.BUY:
                self._cur_buy_vol += take
            else:
                self._cur_sell_vol += take
            rem -= take

            if self._cur_buy_vol + self._cur_sell_vol >= self.bucket_volume:
                self._vpin_buckets.append((self._cur_buy_vol, self._cur_sell_vol))
                self._cur_buy_vol = 0
                self._cur_sell_vol = 0
                self._recompute_vpin()

    def _recompute_vpin(self) -> None:
        if not self._vpin_buckets:
            self._vpin = 0.0
            self._signed_vpin = 0.0
            return
        abs_sum = 0.0
        signed_sum = 0.0
        total_vol = 0.0
        for b_vol, s_vol in self._vpin_buckets:
            abs_sum += abs(b_vol - s_vol)
            signed_sum += b_vol - s_vol
            total_vol += b_vol + s_vol
        if total_vol > 0.0:
            self._vpin = min(1.0, abs_sum / total_vol)
            self._signed_vpin = max(-1.0, min(1.0, signed_sum / total_vol))

    @staticmethod
    def _compute_clean_obi(snapshot: BookSnapshot, spoof_bid: float, spoof_ask: float) -> float:
        """Exponentially depth-weighted OBI discounted by spoof suspicion on each side."""
        w_bid = 0.0
        w_ask = 0.0
        for idx, lvl in enumerate(snapshot.bids[:4]):
            decay = math.exp(-0.7 * idx)
            # Deeper levels (idx >= 1) get stronger spoof penalty if cancel ratio is elevated
            penalty = (1.0 - 0.85 * spoof_bid) if idx >= 1 else (1.0 - 0.35 * spoof_bid)
            w_bid += lvl.total_qty * decay * max(0.05, penalty)

        for idx, lvl in enumerate(snapshot.asks[:4]):
            decay = math.exp(-0.7 * idx)
            penalty = (1.0 - 0.85 * spoof_ask) if idx >= 1 else (1.0 - 0.35 * spoof_ask)
            w_ask += lvl.total_qty * decay * max(0.05, penalty)

        denom = w_bid + w_ask
        if denom <= 1e-9:
            return 0.0
        return max(-1.0, min(1.0, (w_bid - w_ask) / denom))
