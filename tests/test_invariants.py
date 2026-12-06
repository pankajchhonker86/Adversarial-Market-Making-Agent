"""Empirical invariant verification under stress, edge cases, and pathological inputs."""

import math
import random
import unittest

from src.adversaries import SCENARIOS, ScenarioConfig
from src.lob import LimitOrderBook
from src.mm_agent import AdversarialMarketMaker
from src.risk import RiskConfig, RiskGuardrail
from src.simulator import AccountLedger, MarketSimulator
from src.types import BookSnapshot, MarketRegime, OrderType, RiskMode, Side, Trade


class TestSystemInvariants(unittest.TestCase):
    def test_hard_inventory_cap_never_breached_under_extreme_flow(self) -> None:
        risk_cfg = RiskConfig(max_inventory=25, base_quote_qty=8, min_spread_ticks=2)
        agent = AdversarialMarketMaker(agent_id="mm_test", risk_config=risk_cfg)
        sim = MarketSimulator()
        cfg = ScenarioConfig(
            name="Extreme Stress",
            regime=MarketRegime.FLASH_CRASH,
            steps=600,
            diffusive_vol_ticks=2.0,
            jump_prob=0.15,
            jump_size_ticks=12.0,
            jump_drift_ticks=-3.0,
            sniper_intensity=1.0,
            spoof_prob=0.4,
            sweep_burst_prob=0.35,
        )
        res = sim.run([agent], cfg, seed=1234, verify_invariants=True)
        m = res.metrics_by_agent["mm_test"]
        self.assertEqual(m.invariant_violations, 0)
        self.assertLessEqual(m.max_abs_inventory, 25)

    def test_nan_inf_and_crossed_quote_sanitization(self) -> None:
        risk = RiskGuardrail(RiskConfig(max_inventory=50, base_quote_qty=5, min_spread_ticks=2))
        snap = BookSnapshot(
            step=10,
            tick_size=0.01,
            best_bid_ticks=10_000,
            best_ask_ticks=10_002,
            mid_price=float("nan"),
            microprice=float("inf"),
            spread_ticks=2,
            bids=(),
            asks=(),
        )
        # Propose deliberately invalid crossed quotes and NaN reservation/toxicity
        q = risk.sanitize_quote(
            snapshot=snap,
            inventory=48,
            drawdown=10.0,
            raw_bid_ticks=10_010,
            raw_ask_ticks=9_990,
            raw_bid_qty=10,
            raw_ask_qty=10,
            reservation_price=float("nan"),
            fair_value=float("-inf"),
            toxicity_score=float("nan"),
        )
        self.assertLess(q.bid_ticks, q.ask_ticks)
        self.assertGreaterEqual(q.ask_ticks - q.bid_ticks, 2)
        self.assertLessEqual(48 + q.bid_qty, 50)
        self.assertTrue(math.isfinite(q.reservation_price))
        self.assertTrue(math.isfinite(q.fair_value))
        self.assertEqual(q.risk_mode, RiskMode.DEFENSIVE_WIDEN)

    def test_circuit_breaker_liquidate_only_and_halt_modes(self) -> None:
        risk = RiskGuardrail(
            RiskConfig(
                max_inventory=50,
                base_quote_qty=5,
                liquidate_drawdown=500.0,
                halt_drawdown=1000.0,
            )
        )
        snap = BookSnapshot(
            step=1,
            tick_size=0.01,
            best_bid_ticks=9_998,
            best_ask_ticks=10_002,
            mid_price=100.0,
            microprice=100.0,
            spread_ticks=4,
            bids=(),
            asks=(),
        )
        # In LIQUIDATE_ONLY with long inventory -> bid_qty MUST be 0 (reduce-only)
        q_liq = risk.sanitize_quote(
            snapshot=snap,
            inventory=20,
            drawdown=600.0,
            raw_bid_ticks=9_998,
            raw_ask_ticks=10_002,
            raw_bid_qty=5,
            raw_ask_qty=5,
            reservation_price=100.0,
            fair_value=100.0,
            toxicity_score=0.3,
        )
        self.assertEqual(q_liq.risk_mode, RiskMode.LIQUIDATE_ONLY)
        self.assertEqual(q_liq.bid_qty, 0)
        self.assertGreater(q_liq.ask_qty, 0)

        # In HALTED -> both sides must be 0
        q_halt = risk.sanitize_quote(
            snapshot=snap,
            inventory=20,
            drawdown=1200.0,
            raw_bid_ticks=9_998,
            raw_ask_ticks=10_002,
            raw_bid_qty=5,
            raw_ask_qty=5,
            reservation_price=100.0,
            fair_value=100.0,
            toxicity_score=0.9,
        )
        self.assertEqual(q_halt.risk_mode, RiskMode.HALTED)
        self.assertEqual(q_halt.bid_qty, 0)
        self.assertEqual(q_halt.ask_qty, 0)

    def test_accounting_conservation_over_randomized_fills(self) -> None:
        rng = random.Random(999)
        ledger = AccountLedger("mm", initial_cash=50_000.0)
        for i in range(1, 500):
            aggr_side = Side.BUY if rng.random() < 0.5 else Side.SELL
            px = round(100.0 + rng.uniform(-3.0, 3.0), 2)
            qty = rng.randint(1, 10)
            tr = Trade(
                trade_id=i,
                step=i,
                price_ticks=int(round(px * 100)),
                price=px,
                qty=qty,
                aggressor_side=aggr_side,
                maker_order_id=i,
                taker_order_id=i + 10_000,
                maker_agent_id="mm",
                taker_agent_id="taker",
            )
            ledger.apply_trade(tr)
            acct = ledger.snapshot(mark_price=px)
            # Exact accounting identity: NAV == cash + inventory * mark_price
            self.assertAlmostEqual(acct.nav, acct.cash + acct.inventory * px, places=9)

    def test_deterministic_replay_bit_exact(self) -> None:
        sim = MarketSimulator()
        cfg = SCENARIOS["toxic_storm"]
        short_cfg = ScenarioConfig(
            name=cfg.name,
            regime=cfg.regime,
            steps=300,
            diffusive_vol_ticks=cfg.diffusive_vol_ticks,
            jump_prob=cfg.jump_prob,
            jump_size_ticks=cfg.jump_size_ticks,
            sniper_intensity=cfg.sniper_intensity,
            spoof_prob=cfg.spoof_prob,
            sweep_burst_prob=cfg.sweep_burst_prob,
        )
        r1 = sim.run([AdversarialMarketMaker()], short_cfg, seed=2025)
        r2 = sim.run([AdversarialMarketMaker()], short_cfg, seed=2025)
        m1 = r1.metrics_by_agent["mm_adversarial"]
        m2 = r2.metrics_by_agent["mm_adversarial"]
        self.assertEqual(m1.final_pnl, m2.final_pnl)
        self.assertEqual(m1.pnl_series, m2.pnl_series)
        self.assertEqual(m1.inventory_series, m2.inventory_series)


if __name__ == "__main__":
    unittest.main()
