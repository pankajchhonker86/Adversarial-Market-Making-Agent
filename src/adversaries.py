"""Stochastic fundamental process and adversarial/noise order-flow generators."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List

from .lob import LimitOrderBook
from .types import MarketRegime, OrderType, Side, Trade


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for a market simulation scenario."""

    name: str
    regime: MarketRegime
    steps: int = 1200
    tick_size: float = 0.01
    initial_mid_ticks: int = 10_000
    diffusive_vol_ticks: float = 0.75
    jump_prob: float = 0.015
    jump_size_ticks: float = 5.5
    jump_drift_ticks: float = 0.0
    noise_arrival_rate: float = 2.2
    sniper_intensity: float = 0.45
    spoof_prob: float = 0.08
    sweep_burst_prob: float = 0.03


SCENARIOS: Dict[str, ScenarioConfig] = {
    "normal": ScenarioConfig(
        name="Normal Two-Sided Flow",
        regime=MarketRegime.NORMAL,
        steps=1200,
        diffusive_vol_ticks=0.65,
        jump_prob=0.01,
        jump_size_ticks=4.0,
        noise_arrival_rate=2.4,
        sniper_intensity=0.25,
        spoof_prob=0.03,
        sweep_burst_prob=0.01,
    ),
    "toxic_storm": ScenarioConfig(
        name="Informed Sniper & Toxic Flow Storm",
        regime=MarketRegime.TOXIC_STORM,
        steps=1200,
        diffusive_vol_ticks=1.05,
        jump_prob=0.065,
        jump_size_ticks=7.5,
        noise_arrival_rate=2.0,
        sniper_intensity=0.90,
        spoof_prob=0.12,
        sweep_burst_prob=0.10,
    ),
    "spoofing_attack": ScenarioConfig(
        name="Spoofing & Layering Manipulation",
        regime=MarketRegime.SPOOFING_ATTACK,
        steps=1200,
        diffusive_vol_ticks=0.80,
        jump_prob=0.025,
        jump_size_ticks=5.0,
        noise_arrival_rate=2.2,
        sniper_intensity=0.55,
        spoof_prob=0.45,
        sweep_burst_prob=0.06,
    ),
    "flash_crash": ScenarioConfig(
        name="Flash Crash & Volatility Cascade",
        regime=MarketRegime.FLASH_CRASH,
        steps=1200,
        diffusive_vol_ticks=1.55,
        jump_prob=0.085,
        jump_size_ticks=9.0,
        jump_drift_ticks=-2.5,
        noise_arrival_rate=2.3,
        sniper_intensity=0.85,
        spoof_prob=0.15,
        sweep_burst_prob=0.16,
    ),
}


class LatentValueProcess:
    """Regime-switching jump-diffusion fundamental fair value process."""

    def __init__(self, cfg: ScenarioConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.rng = rng
        self.value_ticks: float = float(cfg.initial_mid_ticks)
        self.last_jump_ticks: float = 0.0
        self.informed_bias: int = 0
        self._burst_remaining: int = 0

    def step(self, step_idx: int) -> float:
        """Advance latent fundamental value by one simulation step."""
        # Flash crash regime concentrates severe downside cascade in middle third
        vol_mult = 1.0
        drift = self.cfg.jump_drift_ticks
        jump_prob = self.cfg.jump_prob
        if self.cfg.regime is MarketRegime.FLASH_CRASH:
            if int(0.30 * self.cfg.steps) <= step_idx <= int(0.55 * self.cfg.steps):
                vol_mult = 2.2
                jump_prob = min(0.25, jump_prob * 2.0)
            else:
                drift = 0.2

        diff = self.rng.gauss(0.0, self.cfg.diffusive_vol_ticks * vol_mult)
        jump = 0.0
        if self.rng.random() < jump_prob:
            direction = -1.0 if (drift < 0 and self.rng.random() < 0.72) else self.rng.choice((-1.0, 1.0))
            jump = direction * self.cfg.jump_size_ticks * (0.7 + 0.6 * self.rng.random()) + 0.3 * drift
            self._burst_remaining = self.rng.randint(3, 8)
            self.informed_bias = 1 if jump > 0 else -1
        elif self._burst_remaining > 0:
            self._burst_remaining -= 1
            jump = self.informed_bias * 0.65 * self.cfg.diffusive_vol_ticks
        else:
            self.informed_bias = 0

        self.last_jump_ticks = jump
        self.value_ticks = max(100.0, self.value_ticks + diff + jump)
        return self.value_ticks * self.cfg.tick_size


class AdversarialOrderFlow:
    """Coordinates background liquidity, noise flow, toxic snipers, spoofers, and sweepers."""

    def __init__(self, cfg: ScenarioConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.rng = rng
        self._spoof_ids: List[int] = []
        self._active_spoof_side: Side | None = None

    def maintain_outer_book(self, lob: LimitOrderBook, latent_ticks: float, step: int) -> None:
        """Provide outer passive depth around fundamental value so book remains continuous."""
        lob.cancel_all_for_agent("bg_lp")
        center = int(round(latent_ticks))
        for offset in (4, 7, 11):
            qty = self.rng.randint(8, 16)
            lob.submit_order("bg_lp", Side.BUY, max(1, center - offset), qty, OrderType.LIMIT, step)
            lob.submit_order("bg_lp", Side.SELL, center + offset, qty, OrderType.LIMIT, step)

    def execute_flow(
        self,
        lob: LimitOrderBook,
        latent_ticks: float,
        last_jump_ticks: float,
        informed_bias: int,
        step: int,
    ) -> List[Trade]:
        """Run one step of adversarial and uninformed order-flow arrivals."""
        all_trades: List[Trade] = []

        # 1. Cancel previous step's fleeting spoofing orders BEFORE trading (classic spoofing)
        if self._spoof_ids:
            for oid in self._spoof_ids:
                lob.cancel_order(oid)
            self._spoof_ids.clear()
            # Spoofer hits the opposite side after luring naive microprice followers
            if self._active_spoof_side is not None and self.rng.random() < 0.70:
                hit_side = self._active_spoof_side.opposite
                qty = self.rng.randint(4, 10)
                _, tr = lob.submit_order(
                    "adv_spoofer",
                    hit_side,
                    int(round(latent_ticks)) + (6 if hit_side is Side.BUY else -6),
                    qty,
                    OrderType.IOC,
                    step,
                )
                all_trades.extend(tr)
            self._active_spoof_side = None

        # 2. Uninformed noise traders (balanced spread-capturable liquidity demand)
        n_noise = max(1, int(round(self.rng.expovariate(1.0 / max(0.5, self.cfg.noise_arrival_rate)))))
        n_noise = min(n_noise, 5)
        for _ in range(n_noise):
            side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            qty = self.rng.randint(2, 6)
            # Noise willingness-to-pay spans 1 to 5 ticks past latent value
            aggression = self.rng.randint(1, 5)
            limit_p = int(round(latent_ticks)) + (aggression if side is Side.BUY else -aggression)
            limit_p = max(1, limit_p)
            _, tr = lob.submit_order("noise_trader", side, limit_p, qty, OrderType.IOC, step)
            all_trades.extend(tr)

        # 3. Informed Toxic Snipers: exploit stale quotes whenever BBO lags latent fair value
        if self.rng.random() < self.cfg.sniper_intensity:
            edge_thresh = 0.85
            bb = lob.best_bid_ticks
            ba = lob.best_ask_ticks
            if ba is not None and (latent_ticks - ba) >= edge_thresh:
                snipe_qty = self.rng.randint(4, 14)
                max_pay = int(math.floor(latent_ticks))
                _, tr = lob.submit_order("toxic_sniper", Side.BUY, max(1, max_pay), snipe_qty, OrderType.IOC, step)
                all_trades.extend(tr)
            if bb is not None and (bb - latent_ticks) >= edge_thresh:
                snipe_qty = self.rng.randint(4, 14)
                min_sell = int(math.ceil(latent_ticks))
                _, tr = lob.submit_order("toxic_sniper", Side.SELL, max(1, min_sell), snipe_qty, OrderType.IOC, step)
                all_trades.extend(tr)

        # 4. Clustered Informed Sweep / Flash-Crash Burst (creates strong directional VPIN footprint)
        if informed_bias != 0 or self.rng.random() < self.cfg.sweep_burst_prob:
            burst_side = Side.BUY if informed_bias > 0 else Side.SELL
            if informed_bias == 0:
                burst_side = Side.SELL if self.cfg.regime is MarketRegime.FLASH_CRASH else self.rng.choice((Side.BUY, Side.SELL))
            qty = self.rng.randint(6, 16)
            sweep_p = int(round(latent_ticks)) + (8 if burst_side is Side.BUY else -8)
            _, tr = lob.submit_order("predatory_sweeper", burst_side, max(1, sweep_p), qty, OrderType.IOC, step)
            all_trades.extend(tr)

        # 5. Spoofing / Layering Attack: post large fleeting depth away from immediate fill
        if self.rng.random() < self.cfg.spoof_prob:
            spoof_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            self._active_spoof_side = spoof_side
            bb = lob.best_bid_ticks or int(round(latent_ticks)) - 2
            ba = lob.best_ask_ticks or int(round(latent_ticks)) + 2
            for lvl in range(3):
                qty = self.rng.randint(25, 55)
                if spoof_side is Side.BUY:
                    # Place inside/near top-of-book without crossing best ask to distort microprice
                    px = min(ba - 1, bb + (1 if lvl == 0 else -lvl))
                    px = max(1, px)
                else:
                    px = max(bb + 1, ba - (1 if lvl == 0 else -lvl))
                oid, tr = lob.submit_order("adv_spoofer", spoof_side, px, qty, OrderType.POST_ONLY, step)
                all_trades.extend(tr)
                if oid is not None:
                    self._spoof_ids.append(oid)

        # Suppress unused parameter warning while keeping signature explicit
        _ = last_jump_ticks
        return all_trades
