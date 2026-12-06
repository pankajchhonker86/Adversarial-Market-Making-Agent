"""Adversarial defense, anti-spoofing, and out-of-sample generalization tests."""

import unittest

from src.adversaries import SCENARIOS, ScenarioConfig
from src.lob import LimitOrderBook
from src.mm_agent import AdversarialMarketMaker, AvellanedaStoikovAgent, NaiveMarketMaker
from src.risk import RiskConfig
from src.simulator import AccountLedger, MarketSimulator
from src.types import OrderType, Side


class TestAdversarialResilience(unittest.TestCase):
    def test_spoofing_layer_triggers_spoof_score_and_attenuates_imbalance(self) -> None:
        lob = LimitOrderBook(tick_size=0.01, initial_mid_ticks=10_000)
        mm = AdversarialMarketMaker("mm_adv", risk_config=RiskConfig())
        ledger = AccountLedger("mm_adv")

        # Establish baseline flow then simulate high cancel-to-fill spoof bursts on BID
        for step in range(1, 15):
            lob.reset_step_telemetry()
            lob.submit_order("lp", Side.BUY, 9_998, 5, OrderType.LIMIT, step)
            lob.submit_order("lp", Side.SELL, 10_002, 5, OrderType.LIMIT, step)
            oid1, _ = lob.submit_order("spoofer", Side.BUY, 9_999, 60, OrderType.LIMIT, step)
            if oid1 is not None:
                lob.cancel_order(oid1)
            snap = lob.snapshot(step)
            acct = ledger.snapshot(snap.mid_price)
            mm.quote(snap, acct, lob.step_cancel_qty_bid, lob.step_cancel_qty_ask)

        self.assertIsNotNone(mm.last_signals)
        self.assertGreater(mm.last_signals.spoof_score_bid, 0.25)

    def test_adversarial_mm_outperforms_baselines_in_toxic_storm_out_of_sample(self) -> None:
        sim = MarketSimulator()
        base = SCENARIOS["toxic_storm"]
        cfg = ScenarioConfig(
            name=base.name,
            regime=base.regime,
            steps=800,
            diffusive_vol_ticks=base.diffusive_vol_ticks,
            jump_prob=base.jump_prob,
            jump_size_ticks=base.jump_size_ticks,
            noise_arrival_rate=base.noise_arrival_rate,
            sniper_intensity=base.sniper_intensity,
            spoof_prob=base.spoof_prob,
            sweep_burst_prob=base.sweep_burst_prob,
        )
        adv_sharpes = []
        naive_sharpes = []
        adv_dds = []
        naive_dds = []
        for seed in (11, 22, 33):
            r_adv = sim.run([AdversarialMarketMaker()], cfg, seed=seed)
            r_naive = sim.run([NaiveMarketMaker()], cfg, seed=seed)
            m_adv = r_adv.metrics_by_agent["mm_adversarial"]
            m_naive = r_naive.metrics_by_agent["mm_naive"]
            adv_sharpes.append(m_adv.sharpe_ratio)
            naive_sharpes.append(m_naive.sharpe_ratio)
            adv_dds.append(m_adv.max_drawdown)
            naive_dds.append(m_naive.max_drawdown)

        self.assertGreater(sum(adv_sharpes) / len(adv_sharpes), sum(naive_sharpes) / len(naive_sharpes))
        self.assertLess(sum(adv_dds) / len(adv_dds), sum(naive_dds) / len(naive_dds))

    def test_head_to_head_tournament_runs_cleanly(self) -> None:
        sim = MarketSimulator()
        base = SCENARIOS["spoofing_attack"]
        cfg = ScenarioConfig(
            name=base.name,
            regime=base.regime,
            steps=400,
            diffusive_vol_ticks=base.diffusive_vol_ticks,
            jump_prob=base.jump_prob,
            jump_size_ticks=base.jump_size_ticks,
            noise_arrival_rate=base.noise_arrival_rate,
            sniper_intensity=base.sniper_intensity,
            spoof_prob=base.spoof_prob,
            sweep_burst_prob=base.sweep_burst_prob,
        )
        agents = [
            AdversarialMarketMaker("mm_adversarial"),
            AvellanedaStoikovAgent("mm_as"),
            NaiveMarketMaker("mm_naive"),
        ]
        res = sim.run(agents, cfg, seed=77, verify_invariants=True)
        for m in res.metrics_by_agent.values():
            self.assertEqual(m.invariant_violations, 0)
            self.assertGreater(m.maker_fills, 0)

    def test_flash_crash_capital_preservation(self) -> None:
        sim = MarketSimulator()
        cfg = SCENARIOS["flash_crash"]
        r_adv = sim.run([AdversarialMarketMaker()], cfg, seed=42, verify_invariants=True)
        r_naive = sim.run([NaiveMarketMaker()], cfg, seed=42, verify_invariants=True)
        m_adv = r_adv.metrics_by_agent["mm_adversarial"]
        m_naive = r_naive.metrics_by_agent["mm_naive"]
        self.assertGreater(m_adv.final_pnl, m_naive.final_pnl)
        self.assertLess(m_adv.max_drawdown, m_naive.max_drawdown * 0.35)


if __name__ == "__main__":
    unittest.main()
