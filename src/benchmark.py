"""Reproducible benchmarking, multi-seed out-of-sample evaluation, and stress profiling."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Sequence

import numpy as np

from .adversaries import SCENARIOS, ScenarioConfig
from .mm_agent import AdversarialMarketMaker, AvellanedaStoikovAgent, BaseMarketMaker, NaiveMarketMaker
from .report import format_terminal_table, generate_html_dashboard
from .risk import RiskConfig
from .simulator import AgentMetrics, MarketSimulator, SimulationRunResult


def _build_agent(kind: str, risk_cfg: RiskConfig) -> BaseMarketMaker:
    if kind == "mm_adversarial":
        return AdversarialMarketMaker(agent_id="mm_adversarial", risk_config=risk_cfg)
    if kind == "mm_as":
        return AvellanedaStoikovAgent(agent_id="mm_as", risk_config=risk_cfg)
    if kind == "mm_naive":
        return NaiveMarketMaker(agent_id="mm_naive", risk_config=risk_cfg)
    raise ValueError(f"Unknown agent kind: {kind}")


def run_isolated_multiseed_benchmark(
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    steps: int = 1200,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run apples-to-apples isolated evaluations across multiple out-of-sample seeds."""
    sim = MarketSimulator()
    risk_cfg = RiskConfig()
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    for key, base_cfg in SCENARIOS.items():
        cfg = ScenarioConfig(
            name=base_cfg.name,
            regime=base_cfg.regime,
            steps=steps,
            tick_size=base_cfg.tick_size,
            initial_mid_ticks=base_cfg.initial_mid_ticks,
            diffusive_vol_ticks=base_cfg.diffusive_vol_ticks,
            jump_prob=base_cfg.jump_prob,
            jump_size_ticks=base_cfg.jump_size_ticks,
            jump_drift_ticks=base_cfg.jump_drift_ticks,
            noise_arrival_rate=base_cfg.noise_arrival_rate,
            sniper_intensity=base_cfg.sniper_intensity,
            spoof_prob=base_cfg.spoof_prob,
            sweep_burst_prob=base_cfg.sweep_burst_prob,
        )
        agg: Dict[str, List[AgentMetrics]] = {
            "mm_adversarial": [],
            "mm_as": [],
            "mm_naive": [],
        }
        for seed in seeds:
            for kind in agg:
                agent = _build_agent(kind, risk_cfg)
                res = sim.run([agent], cfg, seed=seed, verify_invariants=True)
                agg[kind].append(res.metrics_by_agent[kind])

        summary[key] = {}
        print(f"\n=== Multi-Seed Isolated Mean ({cfg.name}, seeds={len(seeds)}, steps={steps}) ===")
        print(
            f"{'Agent':<18} {'MeanPnL':>9} {'Sharpe':>7} {'MeanMaxDD':>10} "
            f"{'Max|q|':>7} {'Markout3':>9} {'p50(us)':>8} {'p99(us)':>8}"
        )
        print("-" * 88)
        for kind, runs in agg.items():
            mean_pnl = float(np.mean([r.final_pnl for r in runs]))
            mean_sharpe = float(np.mean([r.sharpe_ratio for r in runs]))
            mean_dd = float(np.mean([r.max_drawdown for r in runs]))
            worst_q = int(max(r.max_abs_inventory for r in runs))
            mean_mo = float(np.mean([r.avg_markout_3 for r in runs]))
            mean_p50 = float(np.mean([r.p50_latency_us for r in runs]))
            mean_p99 = float(np.mean([r.p99_latency_us for r in runs]))
            total_viol = int(sum(r.invariant_violations for r in runs))

            summary[key][kind] = {
                "mean_pnl": round(mean_pnl, 4),
                "mean_sharpe": round(mean_sharpe, 4),
                "mean_max_drawdown": round(mean_dd, 4),
                "worst_abs_inventory": worst_q,
                "mean_markout_3": round(mean_mo, 6),
                "p50_latency_us": round(mean_p50, 2),
                "p99_latency_us": round(mean_p99, 2),
                "invariant_violations": total_viol,
            }
            print(
                f"{kind:<18} {mean_pnl:>9.2f} {mean_sharpe:>7.2f} {mean_dd:>10.2f} "
                f"{worst_q:>7d} {mean_mo:>9.4f} {mean_p50:>8.2f} {mean_p99:>8.2f}"
            )
    return summary


def run_head_to_head_tournament(
    seed: int = 42,
    steps: int = 1200,
) -> List[SimulationRunResult]:
    """Run live head-to-head competition on a shared Limit Order Book."""
    sim = MarketSimulator()
    risk_cfg = RiskConfig()
    results: List[SimulationRunResult] = []

    for base_cfg in SCENARIOS.values():
        cfg = ScenarioConfig(
            name=base_cfg.name,
            regime=base_cfg.regime,
            steps=steps,
            tick_size=base_cfg.tick_size,
            initial_mid_ticks=base_cfg.initial_mid_ticks,
            diffusive_vol_ticks=base_cfg.diffusive_vol_ticks,
            jump_prob=base_cfg.jump_prob,
            jump_size_ticks=base_cfg.jump_size_ticks,
            jump_drift_ticks=base_cfg.jump_drift_ticks,
            noise_arrival_rate=base_cfg.noise_arrival_rate,
            sniper_intensity=base_cfg.sniper_intensity,
            spoof_prob=base_cfg.spoof_prob,
            sweep_burst_prob=base_cfg.sweep_burst_prob,
        )
        agents = [
            _build_agent("mm_adversarial", risk_cfg),
            _build_agent("mm_as", risk_cfg),
            _build_agent("mm_naive", risk_cfg),
        ]
        res = sim.run(agents, cfg, seed=seed, verify_invariants=True)
        results.append(res)
        ordered = sorted(res.metrics_by_agent.values(), key=lambda m: m.final_pnl, reverse=True)
        print(format_terminal_table(f"Head-to-Head Tournament: {cfg.name}", ordered))
    return results


def run_throughput_stress(steps: int = 10_000, seed: int = 777) -> Dict[str, float]:
    """Measure sustained end-to-end ticks/sec and quoting latency under toxic stress."""
    sim = MarketSimulator()
    base = SCENARIOS["toxic_storm"]
    cfg = ScenarioConfig(
        name="10k-Step Throughput Stress",
        regime=base.regime,
        steps=steps,
        tick_size=base.tick_size,
        initial_mid_ticks=base.initial_mid_ticks,
        diffusive_vol_ticks=base.diffusive_vol_ticks,
        jump_prob=base.jump_prob,
        jump_size_ticks=base.jump_size_ticks,
        noise_arrival_rate=base.noise_arrival_rate,
        sniper_intensity=base.sniper_intensity,
        spoof_prob=base.spoof_prob,
        sweep_burst_prob=base.sweep_burst_prob,
    )
    agent = _build_agent("mm_adversarial", RiskConfig())
    t0 = time.perf_counter()
    res = sim.run([agent], cfg, seed=seed, verify_invariants=True)
    elapsed = max(1e-9, time.perf_counter() - t0)
    m = res.metrics_by_agent["mm_adversarial"]

    stats = {
        "steps": float(steps),
        "wall_seconds": round(elapsed, 4),
        "ticks_per_sec": round(steps / elapsed, 2),
        "trades_executed": float(res.total_market_trades),
        "p50_quote_us": round(m.p50_latency_us, 2),
        "p95_quote_us": round(m.p95_latency_us, 2),
        "p99_quote_us": round(m.p99_latency_us, 2),
        "final_pnl": round(m.final_pnl, 2),
        "max_abs_inventory": float(m.max_abs_inventory),
        "invariant_violations": float(m.invariant_violations),
    }
    print(
        f"\n=== Throughput & Latency Stress ({steps} steps) ===\n"
        f"Wall time: {stats['wall_seconds']}s | Throughput: {stats['ticks_per_sec']} ticks/s | "
        f"Trades: {int(stats['trades_executed'])}\n"
        f"Quote Latency -> p50: {stats['p50_quote_us']} us | p95: {stats['p95_quote_us']} us | "
        f"p99: {stats['p99_quote_us']} us | Violations: {int(stats['invariant_violations'])}"
    )
    return stats


def run_all_benchmarks(seed: int = 42, steps: int = 1200, output_dir: str = "reports") -> Dict[str, object]:
    """Run isolated multi-seed benchmarks, head-to-head tournament, stress test, and write artifacts."""
    os.makedirs(output_dir, exist_ok=True)
    isolated = run_isolated_multiseed_benchmark(seeds=(seed, seed + 59, seed + 160, seed + 261, seed + 362), steps=steps)
    tournament = run_head_to_head_tournament(seed=seed, steps=steps)
    stress = run_throughput_stress(steps=10_000, seed=seed + 735)

    dashboard_path = generate_html_dashboard(
        tournament, os.path.join(output_dir, "tournament_dashboard.html")
    )

    payload = {
        "seed": seed,
        "steps": steps,
        "isolated_multiseed": isolated,
        "tournament": {
            r.scenario_name: {
                aid: {
                    k: v
                    for k, v in asdict(m).items()
                    if not k.endswith("_series")
                }
                for aid, m in r.metrics_by_agent.items()
            }
            for r in tournament
        },
        "stress": stress,
        "dashboard_path": dashboard_path,
    }
    json_path = os.path.join(output_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\nReports written to:\n  - {json_path}\n  - {dashboard_path}")
    return payload
