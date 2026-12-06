"""Hard risk guardrails and invariant enforcement layer for market making."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import AccountState, BookSnapshot, QuoteDecision, RiskMode


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Immutable safety bounds and circuit-breaker thresholds."""

    max_inventory: int = 80
    base_quote_qty: int = 5
    min_spread_ticks: int = 2
    max_spread_ticks: int = 120
    cautious_drawdown: float = 250.0
    defensive_drawdown: float = 550.0
    liquidate_drawdown: float = 950.0
    halt_drawdown: float = 1500.0
    toxicity_cautious_threshold: float = 0.62
    toxicity_defensive_threshold: float = 0.85


class RiskGuardrail:
    """Enforces non-negotiable inventory, spread, non-crossing, and drawdown invariants.

    Decouples strategy alpha generation from hard safety guarantees so no strategy
    bug, numerical anomaly, or adversarial market shock can violate invariants.
    """

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        if self.config.max_inventory <= 0:
            raise ValueError("max_inventory must be positive")
        if self.config.min_spread_ticks < 1:
            raise ValueError("min_spread_ticks must be >= 1")

    def evaluate_mode(self, drawdown: float, toxicity_score: float) -> RiskMode:
        """Determine active operational risk regime from drawdown and toxicity."""
        dd = drawdown if math.isfinite(drawdown) else self.config.halt_drawdown
        tox = toxicity_score if math.isfinite(toxicity_score) else 1.0

        if dd >= self.config.halt_drawdown:
            return RiskMode.HALTED
        if dd >= self.config.liquidate_drawdown:
            return RiskMode.LIQUIDATE_ONLY
        if dd >= self.config.defensive_drawdown or tox >= self.config.toxicity_defensive_threshold:
            return RiskMode.DEFENSIVE_WIDEN
        if dd >= self.config.cautious_drawdown or tox >= self.config.toxicity_cautious_threshold:
            return RiskMode.CAUTIOUS
        return RiskMode.NORMAL

    def sanitize_quote(
        self,
        *,
        snapshot: BookSnapshot,
        inventory: int,
        drawdown: float,
        raw_bid_ticks: int,
        raw_ask_ticks: int,
        raw_bid_qty: int,
        raw_ask_qty: int,
        reservation_price: float,
        fair_value: float,
        toxicity_score: float,
        enforce_passive: bool = True,
    ) -> QuoteDecision:
        """Clamp and validate a proposed quote against all non-negotiable invariants."""
        cfg = self.config
        mode = self.evaluate_mode(drawdown, toxicity_score)

        safe_mid = snapshot.mid_price
        if not math.isfinite(safe_mid) or safe_mid <= 0.0:
            safe_mid = 100.0
        mid_ticks = max(10, int(round(safe_mid / snapshot.tick_size)))

        res_p = reservation_price if math.isfinite(reservation_price) and reservation_price > 0 else safe_mid
        fair_p = fair_value if math.isfinite(fair_value) and fair_value > 0 else safe_mid
        tox = min(1.0, max(0.0, toxicity_score)) if math.isfinite(toxicity_score) else 1.0

        bid_ticks = raw_bid_ticks if isinstance(raw_bid_ticks, int) else mid_ticks - 1
        ask_ticks = raw_ask_ticks if isinstance(raw_ask_ticks, int) else mid_ticks + 1

        # Apply mode-specific spread widening / size throttling
        bid_qty = max(0, int(raw_bid_qty))
        ask_qty = max(0, int(raw_ask_qty))

        if mode is RiskMode.DEFENSIVE_WIDEN:
            extra = max(1, cfg.min_spread_ticks)
            bid_ticks -= extra
            ask_ticks += extra
            bid_qty = max(1, bid_qty // 2) if bid_qty > 0 else 0
            ask_qty = max(1, ask_qty // 2) if ask_qty > 0 else 0
        elif mode is RiskMode.LIQUIDATE_ONLY:
            # Reduce-only quoting: zero out inventory-increasing side
            if inventory > 0:
                bid_qty = 0
                ask_qty = min(max(1, cfg.base_quote_qty), inventory)
                ask_ticks = min(ask_ticks, mid_ticks + 1)
            elif inventory < 0:
                ask_qty = 0
                bid_qty = min(max(1, cfg.base_quote_qty), -inventory)
                bid_ticks = max(bid_ticks, mid_ticks - 1)
            else:
                bid_qty = 0
                ask_qty = 0
        elif mode is RiskMode.HALTED:
            bid_qty = 0
            ask_qty = 0

        # Non-crossing against opposing resting BBO for maker safety (post-only discipline)
        if enforce_passive and mode is not RiskMode.LIQUIDATE_ONLY:
            if snapshot.best_ask_ticks is not None:
                bid_ticks = min(bid_ticks, snapshot.best_ask_ticks - 1)
            if snapshot.best_bid_ticks is not None:
                ask_ticks = max(ask_ticks, snapshot.best_bid_ticks + 1)

        # Positive price floor and minimum spread invariant: ask_ticks >= bid_ticks + min_spread_ticks
        bid_ticks = max(1, bid_ticks)
        if ask_ticks < bid_ticks + cfg.min_spread_ticks:
            center = max(bid_ticks + 1, (bid_ticks + ask_ticks) // 2)
            half_min = max(1, (cfg.min_spread_ticks + 1) // 2)
            bid_ticks = max(1, center - half_min)
            ask_ticks = max(bid_ticks + cfg.min_spread_ticks, center + half_min)

        # Cap maximum spread sanity bound
        if ask_ticks - bid_ticks > cfg.max_spread_ticks:
            center = (bid_ticks + ask_ticks) // 2
            half_max = cfg.max_spread_ticks // 2
            bid_ticks = max(1, center - half_max)
            ask_ticks = bid_ticks + cfg.max_spread_ticks

        # Hard inventory ceiling invariant: |inventory + fill| <= max_inventory
        buy_headroom = max(0, cfg.max_inventory - inventory)
        sell_headroom = max(0, cfg.max_inventory + inventory)
        bid_qty = min(bid_qty, buy_headroom)
        ask_qty = min(ask_qty, sell_headroom)

        return QuoteDecision(
            bid_ticks=bid_ticks,
            ask_ticks=ask_ticks,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            reservation_price=res_p,
            fair_value=fair_p,
            toxicity_score=tox,
            risk_mode=mode,
            cancel_existing=True,
        )

    def assert_invariants(self, account: AccountState, quote: QuoteDecision) -> None:
        """Verify runtime invariants; raises AssertionError if any invariant is breached."""
        if abs(account.inventory) > self.config.max_inventory:
            raise AssertionError(
                f"Inventory bound breached: |{account.inventory}| > {self.config.max_inventory}"
            )
        if quote.bid_ticks <= 0 or quote.ask_ticks <= 0:
            raise AssertionError(f"Non-positive quote price: {quote.bid_ticks}/{quote.ask_ticks}")
        if quote.bid_ticks >= quote.ask_ticks:
            raise AssertionError(f"Crossed or locked quote: bid={quote.bid_ticks} >= ask={quote.ask_ticks}")
        if quote.ask_ticks - quote.bid_ticks < self.config.min_spread_ticks:
            raise AssertionError("Spread below minimum floor")
        if account.inventory + quote.bid_qty > self.config.max_inventory:
            raise AssertionError("Bid size would allow inventory ceiling breach")
        if account.inventory - quote.ask_qty < -self.config.max_inventory:
            raise AssertionError("Ask size would allow inventory floor breach")
        if not (math.isfinite(account.cash) and math.isfinite(account.nav)):
            raise AssertionError("Non-finite cash or NAV in accounting state")
