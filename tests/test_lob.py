"""Unit and edge-case tests for the Price-Time Priority Limit Order Book."""

import unittest

from src.lob import LimitOrderBook
from src.types import OrderType, Side


class TestLimitOrderBook(unittest.TestCase):
    def setUp(self) -> None:
        self.lob = LimitOrderBook(tick_size=0.01, initial_mid_ticks=10_000)

    def test_price_time_priority_fifo(self) -> None:
        id1, _ = self.lob.submit_order("maker_a", Side.SELL, 10_005, 5, OrderType.LIMIT, step=1)
        id2, _ = self.lob.submit_order("maker_b", Side.SELL, 10_005, 5, OrderType.LIMIT, step=2)
        self.assertIsNotNone(id1)
        self.assertIsNotNone(id2)

        _, trades = self.lob.submit_order("taker", Side.BUY, 10_005, 7, OrderType.IOC, step=3)
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0].maker_agent_id, "maker_a")
        self.assertEqual(trades[0].qty, 5)
        self.assertEqual(trades[1].maker_agent_id, "maker_b")
        self.assertEqual(trades[1].qty, 2)
        self.assertEqual(self.lob.get_agent_open_qty("maker_b"), (0, 3))

    def test_post_only_rejects_crossing_order(self) -> None:
        self.lob.submit_order("maker", Side.SELL, 10_002, 5, OrderType.LIMIT, step=1)
        oid, trades = self.lob.submit_order("mm", Side.BUY, 10_002, 5, OrderType.POST_ONLY, step=2)
        self.assertIsNone(oid)
        self.assertEqual(trades, [])
        self.assertEqual(self.lob.best_ask_ticks, 10_002)

    def test_ioc_partial_fill_does_not_rest(self) -> None:
        self.lob.submit_order("maker", Side.BUY, 9_998, 4, OrderType.LIMIT, step=1)
        oid, trades = self.lob.submit_order("taker", Side.SELL, 9_998, 10, OrderType.IOC, step=2)
        self.assertIsNone(oid)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].qty, 4)
        self.assertIsNone(self.lob.best_bid_ticks)
        self.assertIsNone(self.lob.best_ask_ticks)

    def test_self_trade_prevention_cancels_resting(self) -> None:
        oid1, _ = self.lob.submit_order("same_agent", Side.SELL, 10_005, 5, OrderType.LIMIT, step=1)
        self.assertIsNotNone(oid1)
        oid2, trades = self.lob.submit_order("same_agent", Side.BUY, 10_006, 5, OrderType.LIMIT, step=2)
        self.assertEqual(trades, [])
        self.assertIsNotNone(oid2)
        # Resting ask was cancelled by STP, incoming buy rests
        self.assertIsNone(self.lob.best_ask_ticks)
        self.assertEqual(self.lob.best_bid_ticks, 10_006)

    def test_cancel_and_invalid_inputs(self) -> None:
        oid, _ = self.lob.submit_order("m1", Side.BUY, 9_995, 6, OrderType.LIMIT, step=1)
        self.assertTrue(self.lob.cancel_order(oid))
        self.assertFalse(self.lob.cancel_order(oid))
        self.assertIsNone(self.lob.best_bid_ticks)

        with self.assertRaises(ValueError):
            self.lob.submit_order("m1", Side.BUY, 9_995, 0, OrderType.LIMIT, step=2)
        with self.assertRaises(ValueError):
            self.lob.submit_order("m1", Side.BUY, 0, 5, OrderType.LIMIT, step=2)


if __name__ == "__main__":
    unittest.main()
