"""Core domain types for the Limit Order Book and Adversarial Market-Making Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Tuple


class Side(IntEnum):
    """Order side encoded as signed integer for vectorized arithmetic."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        """Return the opposing market side."""
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(str, Enum):
    """Supported execution semantics."""

    LIMIT = "LIMIT"
    POST_ONLY = "POST_ONLY"
    IOC = "IOC"
    MARKET = "MARKET"


class RiskMode(str, Enum):
    """Operational safety state enforced by the risk guardrail layer."""

    NORMAL = "NORMAL"
    CAUTIOUS = "CAUTIOUS"
    DEFENSIVE_WIDEN = "DEFENSIVE_WIDEN"
    LIQUIDATE_ONLY = "LIQUIDATE_ONLY"
    HALTED = "HALTED"


class MarketRegime(str, Enum):
    """Macro microstructure regime of the simulated environment."""

    NORMAL = "NORMAL"
    HIGH_VOL = "HIGH_VOL"
    TOXIC_STORM = "TOXIC_STORM"
    SPOOFING_ATTACK = "SPOOFING_ATTACK"
    FLASH_CRASH = "FLASH_CRASH"


@dataclass(slots=True)
class Order:
    """Mutable resting or incoming order on the Limit Order Book."""

    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    remaining_qty: int
    order_type: OrderType
    timestamp_step: int
    seq_id: int = 0


@dataclass(frozen=True, slots=True)
class Trade:
    """Immutable execution print emitted by the matching engine."""

    trade_id: int
    step: int
    price_ticks: int
    price: float
    qty: int
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: str
    taker_agent_id: str


@dataclass(frozen=True, slots=True)
class PriceLevelView:
    """Aggregated level-2 order book level."""

    price_ticks: int
    price: float
    total_qty: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Immutable L2 market snapshot at the end of an event tick."""

    step: int
    tick_size: float
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    mid_price: float
    microprice: float
    spread_ticks: int
    bids: Tuple[PriceLevelView, ...]
    asks: Tuple[PriceLevelView, ...]
    recent_trades: Tuple[Trade, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    """Two-sided quoting instruction produced by a market-making agent."""

    bid_ticks: int
    ask_ticks: int
    bid_qty: int
    ask_qty: int
    reservation_price: float
    fair_value: float
    toxicity_score: float
    risk_mode: RiskMode
    cancel_existing: bool = True


@dataclass(frozen=True, slots=True)
class AccountState:
    """Exact cash, inventory, and mark-to-market accounting state."""

    agent_id: str
    cash: float
    inventory: int
    realized_pnl: float
    mark_to_market_pnl: float
    nav: float
    peak_nav: float
    drawdown: float
    volume_traded: int
    fills_count: int
    maker_fills: int
    taker_fills: int
