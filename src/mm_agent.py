"""Market-making agent strategies: Adversarial MM, Standard Avellaneda-Stoikov, and Naive."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .risk import RiskConfig, RiskGuardrail
from .toxicity import ToxicityEstimator, ToxicitySignals
from .types import AccountState, BookSnapshot, QuoteDecision


@dataclass(frozen=True, slots=True)
class AdversarialMMConfig:
    """Hyperparameters for the Adversarial Market-Making Agent."""

    gamma_base: float = 4.2
    kappa_base: float = 85.0
    tau_horizon: float = 1.0
    vpin_spread_mult: float = 1.05
    jump_spread_mult: float = 0.55
    flow_shift_mult: float = 1.35
    adverse_markout_mult: float = 1.25
    clean_obi_mult: float = 0.45
    base_half_spread_ticks: float = 1.0


class BaseMarketMaker(ABC):
    """Abstract interface for competing market-making agents."""

    def __init__(self, agent_id: str, risk_config: RiskConfig | None = None) -> None:
        self.agent_id = agent_id
        self.risk = RiskGuardrail(risk_config)

    @abstractmethod
    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step_cancel_qty_bid: int = 0,
        step_cancel_qty_ask: int = 0,
    ) -> QuoteDecision:
        """Compute two-sided quote instruction given current observable state."""


class NaiveMarketMaker(BaseMarketMaker):
    """Symmetric fixed-spread baseline quoter around raw mid-price."""

    def __init__(
        self,
        agent_id: str = "mm_naive",
        half_spread_ticks: int = 2,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.half_spread_ticks = max(1, half_spread_ticks)

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step_cancel_qty_bid: int = 0,
        step_cancel_qty_ask: int = 0,
    ) -> QuoteDecision:
        mid_ticks = max(10, int(round(snapshot.mid_price / snapshot.tick_size)))
        raw_bid = mid_ticks - self.half_spread_ticks
        raw_ask = mid_ticks + self.half_spread_ticks
        qty = self.risk.config.base_quote_qty
        return self.risk.sanitize_quote(
            snapshot=snapshot,
            inventory=account.inventory,
            drawdown=account.drawdown,
            raw_bid_ticks=raw_bid,
            raw_ask_ticks=raw_ask,
            raw_bid_qty=qty,
            raw_ask_qty=qty,
            reservation_price=snapshot.mid_price,
            fair_value=snapshot.mid_price,
            toxicity_score=0.0,
            enforce_passive=True,
        )


class AvellanedaStoikovAgent(BaseMarketMaker):
    """Classic Avellaneda-Stoikov inventory-skewed MM without toxicity/spoof defense."""

    def __init__(
        self,
        agent_id: str = "mm_as",
        gamma: float = 4.5,
        kappa: float = 75.0,
        tau: float = 1.0,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.gamma = gamma
        self.kappa = kappa
        self.tau = tau
        self._prev_mid: float | None = None
        self._var_ewma: float = 0.0004

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step_cancel_qty_bid: int = 0,
        step_cancel_qty_ask: int = 0,
    ) -> QuoteDecision:
        mid = snapshot.mid_price
        if self._prev_mid is not None:
            ret = mid - self._prev_mid
            self._var_ewma = 0.15 * (ret * ret) + 0.85 * self._var_ewma
        self._prev_mid = mid

        sigma2 = max(self._var_ewma, 1e-6)
        # Uses raw microprice directly (vulnerable to spoofing / layering)
        fair = snapshot.microprice
        reservation = fair - account.inventory * self.gamma * sigma2 * self.tau
        half_spread = 0.5 * self.gamma * sigma2 * self.tau + (1.0 / self.gamma) * math.log(
            1.0 + self.gamma / self.kappa
        )
        half_spread = max(half_spread, 1.0 * snapshot.tick_size)

        raw_bid = int(math.floor((reservation - half_spread) / snapshot.tick_size))
        raw_ask = int(math.ceil((reservation + half_spread) / snapshot.tick_size))
        qty = self.risk.config.base_quote_qty

        return self.risk.sanitize_quote(
            snapshot=snapshot,
            inventory=account.inventory,
            drawdown=account.drawdown,
            raw_bid_ticks=raw_bid,
            raw_ask_ticks=raw_ask,
            raw_bid_qty=qty,
            raw_ask_qty=qty,
            reservation_price=reservation,
            fair_value=fair,
            toxicity_score=0.0,
            enforce_passive=True,
        )


class AdversarialMarketMaker(BaseMarketMaker):
    """Toxicity-aware, spoof-resistant Avellaneda-Stoikov + Glosten-Milgrom MM agent."""

    def __init__(
        self,
        agent_id: str = "mm_adversarial",
        config: AdversarialMMConfig | None = None,
        risk_config: RiskConfig | None = None,
        bucket_volume: int = 40,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.cfg = config or AdversarialMMConfig()
        self.estimator = ToxicityEstimator(
            agent_id=agent_id,
            bucket_volume=bucket_volume,
            n_vpin_buckets=14,
            markout_horizon=3,
            initial_sigma=0.04,
        )
        self._fair_ema: float | None = None
        self.last_signals: ToxicitySignals | None = None

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step_cancel_qty_bid: int = 0,
        step_cancel_qty_ask: int = 0,
    ) -> QuoteDecision:
        sig = self.estimator.update(
            snapshot=snapshot,
            step_cancel_qty_bid=step_cancel_qty_bid,
            step_cancel_qty_ask=step_cancel_qty_ask,
        )
        self.last_signals = sig

        tick = snapshot.tick_size
        mid = snapshot.mid_price
        max_spoof = max(sig.spoof_score_bid, sig.spoof_score_ask)
        if self._fair_ema is None:
            self._fair_ema = mid
        else:
            # Track fast on real trade-backed jumps, anchor to EMA during spoofed books
            alpha_mid = 0.65 if sig.jump_zscore > 1.8 else max(0.12, 0.45 * (1.0 - 0.70 * max_spoof))
            self._fair_ema = alpha_mid * mid + (1.0 - alpha_mid) * self._fair_ema

        # 1. Spoof-resistant fair value estimate (no lagging VPIN directional bias)
        half_book_spread = max(tick, 0.5 * snapshot.spread_ticks * tick)
        mid_weight = max(0.35, 0.78 * (1.0 - 0.55 * max_spoof))
        fair_value = (
            mid_weight * mid
            + (1.0 - mid_weight) * self._fair_ema
            + self.cfg.clean_obi_mult * sig.clean_book_imbalance * half_book_spread
        )

        # 2. Nonlinear inventory & toxicity-scaled risk aversion
        inv_ratio = abs(account.inventory) / max(1, self.risk.config.max_inventory)
        gamma_eff = (
            self.cfg.gamma_base
            * (1.0 + 4.5 * inv_ratio * inv_ratio)
            * (1.0 + 2.4 * sig.composite_toxicity)
        )
        sigma2 = max(sig.sigma * sig.sigma, 1e-6)
        reservation = fair_value - account.inventory * gamma_eff * sigma2 * self.cfg.tau_horizon

        # 3. Glosten-Milgrom + Avellaneda-Stoikov asymmetric half-spreads
        kappa_eff = max(12.0, self.cfg.kappa_base * (1.0 - 0.60 * sig.composite_toxicity))
        as_half = 0.5 * gamma_eff * sigma2 * self.cfg.tau_horizon + (1.0 / gamma_eff) * math.log(
            1.0 + gamma_eff / kappa_eff
        )
        tox_cushion = (
            self.cfg.vpin_spread_mult * sig.vpin * sig.sigma
            + self.cfg.jump_spread_mult * max(0.0, sig.jump_zscore - 1.4) * sig.sigma
        )
        base_half = max(self.cfg.base_half_spread_ticks * tick, as_half)

        # Asymmetric adverse-selection & inventory-unwind protection:
        # Never over-widen the inventory-reducing side; focus toxicity defense on the threatened/increasing side.
        toxic_buy_pressure = max(0.0, sig.signed_flow_imbalance)
        toxic_sell_pressure = max(0.0, -sig.signed_flow_imbalance)

        bid_tox_mult = 0.35 if account.inventory < -3 else 1.0
        ask_tox_mult = 0.35 if account.inventory > 3 else 1.0

        bid_half = (
            base_half
            + bid_tox_mult
            * (
                tox_cushion
                + 2.2 * toxic_sell_pressure * sig.sigma
                + self.cfg.adverse_markout_mult * sig.adverse_selection_bid
            )
            + 1.5 * tick * sig.spoof_score_ask
        )
        ask_half = (
            base_half
            + ask_tox_mult
            * (
                tox_cushion
                + 2.2 * toxic_buy_pressure * sig.sigma
                + self.cfg.adverse_markout_mult * sig.adverse_selection_ask
            )
            + 1.5 * tick * sig.spoof_score_bid
        )

        raw_bid = int(math.floor((reservation - bid_half) / tick))
        raw_ask = int(math.ceil((reservation + ask_half) / tick))

        # 4. Toxicity & inventory-aware quote sizing (avoid catching falling knives in toxic regimes)
        base_qty = self.risk.config.base_quote_qty
        tox_throttle = max(0.35, 1.0 - 0.55 * sig.composite_toxicity)
        soft_inv_limit = max(20.0, 0.45 * self.risk.config.max_inventory)
        bid_size_scale = tox_throttle * (1.0 - 0.75 * max(0.0, account.inventory / soft_inv_limit))
        ask_size_scale = tox_throttle * (1.0 - 0.75 * max(0.0, -account.inventory / soft_inv_limit))

        # Keep strong unwind capacity on inventory-reducing side
        if account.inventory > 5:
            ask_size_scale = max(ask_size_scale, 0.90)
        elif account.inventory < -5:
            bid_size_scale = max(bid_size_scale, 0.90)

        raw_bid_qty = 0 if (sig.composite_toxicity > 0.68 and account.inventory >= 10) else max(
            1, int(round(base_qty * max(0.20, bid_size_scale)))
        )
        raw_ask_qty = 0 if (sig.composite_toxicity > 0.68 and account.inventory <= -10) else max(
            1, int(round(base_qty * max(0.20, ask_size_scale)))
        )

        return self.risk.sanitize_quote(
            snapshot=snapshot,
            inventory=account.inventory,
            drawdown=account.drawdown,
            raw_bid_ticks=raw_bid,
            raw_ask_ticks=raw_ask,
            raw_bid_qty=raw_bid_qty,
            raw_ask_qty=raw_ask_qty,
            reservation_price=reservation,
            fair_value=fair_value,
            toxicity_score=sig.composite_toxicity,
            enforce_passive=True,
        )
