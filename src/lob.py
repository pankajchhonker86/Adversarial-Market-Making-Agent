"""Deterministic price-time priority Limit Order Book with integer tick pricing."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Tuple

from .types import BookSnapshot, Order, OrderType, PriceLevelView, Side, Trade


class LimitOrderBook:
    """Price-time priority Limit Order Book (LOB).

    Uses integer ticks (`price_ticks`) internally so matching, spread checks,
    and tick-grid alignment are exact without IEEE-754 floating-point drift.
    """

    def __init__(self, tick_size: float = 0.01, initial_mid_ticks: int = 10_000) -> None:
        if tick_size <= 0.0:
            raise ValueError("tick_size must be positive")
        if initial_mid_ticks <= 0:
            raise ValueError("initial_mid_ticks must be positive")

        self.tick_size: float = float(tick_size)
        self._last_mid_price: float = initial_mid_ticks * self.tick_size

        # Sorted ascending price levels for O(1) best-price lookup:
        # best_bid = _bid_prices[-1], best_ask = _ask_prices[0]
        self._bid_prices: List[int] = []
        self._ask_prices: List[int] = []
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}

        self._orders_by_id: Dict[int, Order] = {}
        self._agent_orders: Dict[str, set[int]] = defaultdict(set)

        self._next_order_id: int = 1
        self._next_trade_id: int = 1
        self._next_seq_id: int = 1

        # Public microstructure telemetry (no hidden agent labels leaked)
        self.step_cancel_qty_bid: int = 0
        self.step_cancel_qty_ask: int = 0
        self.step_added_qty_bid: int = 0
        self.step_added_qty_ask: int = 0
        self._recent_trades: List[Trade] = []

    def reset_step_telemetry(self) -> None:
        """Reset per-step public book-event counters at the start of a simulation step."""
        self.step_cancel_qty_bid = 0
        self.step_cancel_qty_ask = 0
        self.step_added_qty_bid = 0
        self.step_added_qty_ask = 0
        self._recent_trades.clear()

    @property
    def best_bid_ticks(self) -> Optional[int]:
        """Highest resting bid price in ticks, or None if bid side is empty."""
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask_ticks(self) -> Optional[int]:
        """Lowest resting ask price in ticks, or None if ask side is empty."""
        return self._ask_prices[0] if self._ask_prices else None

    def mid_price(self) -> float:
        """Current mid-price in currency units, falling back smoothly if one-sided."""
        bb = self.best_bid_ticks
        ba = self.best_ask_ticks
        if bb is not None and ba is not None:
            self._last_mid_price = 0.5 * (bb + ba) * self.tick_size
        elif bb is not None:
            self._last_mid_price = (bb + 0.5) * self.tick_size
        elif ba is not None:
            self._last_mid_price = max(1.0, ba - 0.5) * self.tick_size
        return self._last_mid_price

    def microprice(self) -> float:
        """Volume-weighted top-of-book microprice."""
        bb = self.best_bid_ticks
        ba = self.best_ask_ticks
        if bb is None or ba is None:
            return self.mid_price()
        bid_qty = sum(o.remaining_qty for o in self._bids[bb])
        ask_qty = sum(o.remaining_qty for o in self._asks[ba])
        denom = bid_qty + ask_qty
        if denom <= 0:
            return 0.5 * (bb + ba) * self.tick_size
        return ((bb * ask_qty + ba * bid_qty) / denom) * self.tick_size

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        price_ticks: int,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        step: int = 0,
    ) -> Tuple[Optional[int], List[Trade]]:
        """Submit an order to the matching engine.

        Returns `(resting_order_id_or_None, executed_trades)`.
        Enforces strict non-negative sizes, tick validity, Post-Only protection,
        and Self-Trade Prevention (STP).
        """
        if qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        if order_type is not OrderType.MARKET and price_ticks <= 0:
            raise ValueError(f"Non-market order price_ticks must be positive, got {price_ticks}")

        # Post-Only orders are rejected immediately if they would cross the spread
        if order_type is OrderType.POST_ONLY:
            if side is Side.BUY and self.best_ask_ticks is not None and price_ticks >= self.best_ask_ticks:
                return None, []
            if side is Side.SELL and self.best_bid_ticks is not None and price_ticks <= self.best_bid_ticks:
                return None, []

        order_id = self._next_order_id
        self._next_order_id += 1
        seq_id = self._next_seq_id
        self._next_seq_id += 1

        effective_price = price_ticks
        if order_type is OrderType.MARKET:
            effective_price = 10_000_000 if side is Side.BUY else 1

        incoming = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=effective_price,
            qty=qty,
            remaining_qty=qty,
            order_type=order_type,
            timestamp_step=step,
            seq_id=seq_id,
        )

        trades = self._match(incoming, step)

        # Only resting LIMIT / POST_ONLY orders remain on the book
        if incoming.remaining_qty > 0 and order_type in (OrderType.LIMIT, OrderType.POST_ONLY):
            self._add_resting(incoming)
            return incoming.order_id, trades

        return None, trades

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and removed."""
        order = self._orders_by_id.pop(order_id, None)
        if order is None:
            return False

        self._agent_orders[order.agent_id].discard(order_id)
        if order.side is Side.BUY:
            self.step_cancel_qty_bid += order.remaining_qty
            self._remove_from_level(self._bids, self._bid_prices, order)
        else:
            self.step_cancel_qty_ask += order.remaining_qty
            self._remove_from_level(self._asks, self._ask_prices, order)
        return True

    def cancel_all_for_agent(self, agent_id: str, side: Optional[Side] = None) -> int:
        """Cancel all resting orders belonging to `agent_id` (optionally filtered by side)."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled = 0
        for oid in order_ids:
            order = self._orders_by_id.get(oid)
            if order is None:
                continue
            if side is not None and order.side is not side:
                continue
            if self.cancel_order(oid):
                cancelled += 1
        return cancelled

    def get_agent_open_qty(self, agent_id: str) -> Tuple[int, int]:
        """Return `(open_bid_qty, open_ask_qty)` for `agent_id`."""
        bid_qty = 0
        ask_qty = 0
        for oid in self._agent_orders.get(agent_id, ()):
            order = self._orders_by_id.get(oid)
            if order is None:
                continue
            if order.side is Side.BUY:
                bid_qty += order.remaining_qty
            else:
                ask_qty += order.remaining_qty
        return bid_qty, ask_qty

    def snapshot(self, step: int, depth: int = 5) -> BookSnapshot:
        """Create an immutable L2 market snapshot up to `depth` levels per side."""
        bids: List[PriceLevelView] = []
        for p in reversed(self._bid_prices[-depth:]):
            q = self._bids[p]
            bids.append(
                PriceLevelView(
                    price_ticks=p,
                    price=p * self.tick_size,
                    total_qty=sum(o.remaining_qty for o in q),
                    order_count=len(q),
                )
            )

        asks: List[PriceLevelView] = []
        for p in self._ask_prices[:depth]:
            q = self._asks[p]
            asks.append(
                PriceLevelView(
                    price_ticks=p,
                    price=p * self.tick_size,
                    total_qty=sum(o.remaining_qty for o in q),
                    order_count=len(q),
                )
            )

        bb = self.best_bid_ticks
        ba = self.best_ask_ticks
        spread_ticks = (ba - bb) if (bb is not None and ba is not None) else 0
        return BookSnapshot(
            step=step,
            tick_size=self.tick_size,
            best_bid_ticks=bb,
            best_ask_ticks=ba,
            mid_price=self.mid_price(),
            microprice=self.microprice(),
            spread_ticks=spread_ticks,
            bids=tuple(bids),
            asks=tuple(asks),
            recent_trades=tuple(self._recent_trades),
        )

    def _match(self, incoming: Order, step: int) -> List[Trade]:
        trades: List[Trade] = []
        if incoming.side is Side.BUY:
            opp_levels = self._asks
            opp_prices = self._ask_prices
            can_cross = lambda opp_p: incoming.price_ticks >= opp_p
        else:
            opp_levels = self._bids
            opp_prices = self._bid_prices
            can_cross = lambda opp_p: incoming.price_ticks <= opp_p

        while incoming.remaining_qty > 0 and opp_prices:
            best_opp_price = opp_prices[0] if incoming.side is Side.BUY else opp_prices[-1]
            if not can_cross(best_opp_price):
                break

            level_queue = opp_levels[best_opp_price]
            while incoming.remaining_qty > 0 and level_queue:
                maker = level_queue[0]
                # Self-Trade Prevention (Cancel-Resting): prevents artificial volume & self-fills
                if maker.agent_id == incoming.agent_id:
                    level_queue.popleft()
                    self._orders_by_id.pop(maker.order_id, None)
                    self._agent_orders[maker.agent_id].discard(maker.order_id)
                    continue

                fill_qty = min(incoming.remaining_qty, maker.remaining_qty)
                incoming.remaining_qty -= fill_qty
                maker.remaining_qty -= fill_qty

                trade = Trade(
                    trade_id=self._next_trade_id,
                    step=step,
                    price_ticks=maker.price_ticks,
                    price=maker.price_ticks * self.tick_size,
                    qty=fill_qty,
                    aggressor_side=incoming.side,
                    maker_order_id=maker.order_id,
                    taker_order_id=incoming.order_id,
                    maker_agent_id=maker.agent_id,
                    taker_agent_id=incoming.agent_id,
                )
                self._next_trade_id += 1
                trades.append(trade)
                self._recent_trades.append(trade)

                if maker.remaining_qty == 0:
                    level_queue.popleft()
                    self._orders_by_id.pop(maker.order_id, None)
                    self._agent_orders[maker.agent_id].discard(maker.order_id)

            if not level_queue:
                del opp_levels[best_opp_price]
                if incoming.side is Side.BUY:
                    opp_prices.pop(0)
                else:
                    opp_prices.pop()

        # Keep last mid fresh after fills
        self.mid_price()
        return trades

    def _add_resting(self, order: Order) -> None:
        self._orders_by_id[order.order_id] = order
        self._agent_orders[order.agent_id].add(order.order_id)
        if order.side is Side.BUY:
            levels = self._bids
            prices = self._bid_prices
            self.step_added_qty_bid += order.remaining_qty
        else:
            levels = self._asks
            prices = self._ask_prices
            self.step_added_qty_ask += order.remaining_qty

        if order.price_ticks not in levels:
            levels[order.price_ticks] = deque()
            insort(prices, order.price_ticks)
        levels[order.price_ticks].append(order)

    @staticmethod
    def _remove_from_level(
        levels: Dict[int, Deque[Order]],
        prices: List[int],
        order: Order,
    ) -> None:
        queue = levels.get(order.price_ticks)
        if queue is None:
            return
        try:
            queue.remove(order)
        except ValueError:
            return
        if not queue:
            del levels[order.price_ticks]
            idx = bisect_left(prices, order.price_ticks)
            if idx < len(prices) and prices[idx] == order.price_ticks:
                prices.pop(idx)
