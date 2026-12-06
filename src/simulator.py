"""Deterministic multi-agent market simulator and head-to-head tournament arena."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from .adversaries import AdversarialOrderFlow, LatentValueProcess, ScenarioConfig
from .lob import LimitOrderBook
from .mm_agent import AdversarialMarketMaker, BaseMarketMaker
from .types import AccountState, OrderType, QuoteDecision, Side, Trade


class AccountLedger:
    """Exact cash, inventory, average-cost realized PnL, and NAV tracker."""

    def __init__(self, agent_id: str, initial_cash: float = 100_000.0) -> None:
        self.agent_id = agent_id
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.inventory: int = 0
        self.avg_cost: float = 0.0
        self.realized_pnl: float = 0.0
        self.peak_nav: float = float(initial_cash)
        self.max_drawdown: float = 0.0
        self.volume_traded: int = 0
        self.fills_count: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0

    def apply_trade(self, trade: Trade) -> None:
        """Update cash, inventory, and realized PnL upon trade execution."""
        if trade.maker_agent_id == self.agent_id and trade.taker_agent_id == self.agent_id:
            raise AssertionError(f"Self-trade invariant violated for {self.agent_id}")

        if trade.maker_agent_id == self.agent_id:
            signed_side = trade.aggressor_side.opposite
            self.maker_fills += 1
        elif trade.taker_agent_id == self.agent_id:
            signed_side = trade.aggressor_side
            self.taker_fills += 1
        else:
            return

        qty = trade.qty
        px = trade.price
        signed_qty = int(signed_side) * qty
        self.cash -= signed_qty * px
        self.volume_traded += qty
        self.fills_count += 1

        # Exact FIFO/average-cost realized PnL update
        if self.inventory == 0 or (self.inventory > 0 and signed_qty > 0) or (self.inventory < 0 and signed_qty < 0):
            total_abs = abs(self.inventory) + qty
            self.avg_cost = (abs(self.inventory) * self.avg_cost + qty * px) / max(1, total_abs)
            self.inventory += signed_qty
        else:
            close_qty = min(abs(self.inventory), qty)
            pnl_per_unit = (px - self.avg_cost) if self.inventory > 0 else (self.avg_cost - px)
            self.realized_pnl += close_qty * pnl_per_unit
            new_inv = self.inventory + signed_qty
            if (self.inventory > 0 and new_inv < 0) or (self.inventory < 0 and new_inv > 0):
                self.avg_cost = px
            elif new_inv == 0:
                self.avg_cost = 0.0
            self.inventory = new_inv

    def snapshot(self, mark_price: float) -> AccountState:
        """Compute current mark-to-market NAV and drawdown without mutating history."""
        nav = self.cash + self.inventory * mark_price
        if nav > self.peak_nav:
            self.peak_nav = nav
        drawdown = max(0.0, self.peak_nav - nav)
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
        return AccountState(
            agent_id=self.agent_id,
            cash=self.cash,
            inventory=self.inventory,
            realized_pnl=self.realized_pnl,
            mark_to_market_pnl=nav - self.initial_cash,
            nav=nav,
            peak_nav=self.peak_nav,
            drawdown=drawdown,
            volume_traded=self.volume_traded,
            fills_count=self.fills_count,
            maker_fills=self.maker_fills,
            taker_fills=self.taker_fills,
        )


@dataclass
class AgentMetrics:
    """Comprehensive performance, risk, and latency metrics for one MM agent."""

    agent_id: str
    final_pnl: float
    realized_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_abs_inventory: int
    rms_inventory: float
    volume_traded: int
    maker_fills: int
    avg_markout_3: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    invariant_violations: int
    pnl_series: List[float] = field(default_factory=list)
    inventory_series: List[int] = field(default_factory=list)
    vpin_series: List[float] = field(default_factory=list)
    spread_series: List[int] = field(default_factory=list)


@dataclass
class SimulationRunResult:
    """Output of a single or head-to-head simulation run."""

    scenario_name: str
    steps: int
    seed: int
    total_market_trades: int
    mid_series: List[float]
    metrics_by_agent: Dict[str, AgentMetrics]


class MarketSimulator:
    """Runs isolated or head-to-head multi-agent LOB simulations with invariant checks."""

    def __init__(self, initial_cash: float = 100_000.0) -> None:
        self.initial_cash = initial_cash

    def run(
        self,
        agents: Sequence[BaseMarketMaker],
        scenario: ScenarioConfig,
        seed: int = 42,
        verify_invariants: bool = True,
    ) -> SimulationRunResult:
        """Execute a deterministic simulation with one or more MM agents on a shared LOB."""
        rng = random.Random(seed)
        lob = LimitOrderBook(tick_size=scenario.tick_size, initial_mid_ticks=scenario.initial_mid_ticks)
        latent = LatentValueProcess(scenario, rng)
        flow = AdversarialOrderFlow(scenario, rng)

        ledgers: Dict[str, AccountLedger] = {a.agent_id: AccountLedger(a.agent_id, self.initial_cash) for a in agents}
        latencies_ns: Dict[str, List[int]] = {a.agent_id: [] for a in agents}
        pnl_hist: Dict[str, List[float]] = {a.agent_id: [] for a in agents}
        inv_hist: Dict[str, List[int]] = {a.agent_id: [] for a in agents}
        vpin_hist: Dict[str, List[float]] = {a.agent_id: [] for a in agents}
        spread_hist: Dict[str, List[int]] = {a.agent_id: [] for a in agents}
        violations: Dict[str, int] = {a.agent_id: 0 for a in agents}
        # Track maker fill records for exact post-fill markout evaluation (t + 3)
        fill_records: Dict[str, List[tuple[int, Side, float, int]]] = {a.agent_id: [] for a in agents}

        mid_series: List[float] = []
        total_trades = 0

        # Seed initial two-sided outer book before step 0
        flow.maintain_outer_book(lob, latent.value_ticks, step=0)

        for step in range(scenario.steps):
            lob.reset_step_telemetry()
            snapshot = lob.snapshot(step=step, depth=5)
            cancel_b = lob.step_cancel_qty_bid
            cancel_a = lob.step_cancel_qty_ask

            # Randomize quote update order in head-to-head mode to avoid queue-priority bias
            agent_order = list(agents)
            if len(agent_order) > 1:
                rng.shuffle(agent_order)

            decisions: Dict[str, QuoteDecision] = {}
            for agent in agent_order:
                ledger = ledgers[agent.agent_id]
                acct = ledger.snapshot(snapshot.mid_price)

                t0 = time.perf_counter_ns()
                decision = agent.quote(
                    snapshot=snapshot,
                    account=acct,
                    step_cancel_qty_bid=cancel_b,
                    step_cancel_qty_ask=cancel_a,
                )
                t1 = time.perf_counter_ns()
                latencies_ns[agent.agent_id].append(t1 - t0)
                decisions[agent.agent_id] = decision

                if verify_invariants:
                    try:
                        agent.risk.assert_invariants(acct, decision)
                    except AssertionError:
                        violations[agent.agent_id] += 1
                        raise

                # Replace agent's resting quotes atomically
                if decision.cancel_existing:
                    lob.cancel_all_for_agent(agent.agent_id)
                if decision.bid_qty > 0:
                    _, tr_b = lob.submit_order(
                        agent.agent_id, Side.BUY, decision.bid_ticks, decision.bid_qty, OrderType.POST_ONLY, step
                    )
                    for t in tr_b:
                        self._record_trade(t, ledgers, fill_records)
                        total_trades += 1
                if decision.ask_qty > 0:
                    _, tr_a = lob.submit_order(
                        agent.agent_id, Side.SELL, decision.ask_ticks, decision.ask_qty, OrderType.POST_ONLY, step
                    )
                    for t in tr_a:
                        self._record_trade(t, ledgers, fill_records)
                        total_trades += 1

            # Causal shock & flow: latent fundamental moves AFTER MM quotes rest on book
            latent_price = latent.step(step)
            latent_ticks = latent_price / scenario.tick_size

            # Execute adversarial and uninformed order flow against current resting quotes
            step_trades = flow.execute_flow(
                lob=lob,
                latent_ticks=latent_ticks,
                last_jump_ticks=latent.last_jump_ticks,
                informed_bias=latent.informed_bias,
                step=step,
            )
            for t in step_trades:
                self._record_trade(t, ledgers, fill_records)
                total_trades += 1

            # Refresh outer background book around new latent value for next step's snapshot
            flow.maintain_outer_book(lob, latent_ticks, step)

            # Mark-to-market at end-of-step mid price & verify post-fill inventory invariants
            end_mid = lob.mid_price()
            mid_series.append(end_mid)
            for agent in agents:
                aid = agent.agent_id
                acct = ledgers[aid].snapshot(end_mid)
                if verify_invariants and abs(acct.inventory) > agent.risk.config.max_inventory:
                    violations[aid] += 1
                    raise AssertionError(
                        f"Post-fill inventory invariant breached for {aid}: {acct.inventory}"
                    )
                pnl_hist[aid].append(acct.mark_to_market_pnl)
                inv_hist[aid].append(acct.inventory)
                spread_hist[aid].append(decisions[aid].ask_ticks - decisions[aid].bid_ticks)
                if isinstance(agent, AdversarialMarketMaker) and agent.last_signals is not None:
                    vpin_hist[aid].append(agent.last_signals.vpin)
                else:
                    vpin_hist[aid].append(0.0)

        metrics: Dict[str, AgentMetrics] = {}
        for agent in agents:
            aid = agent.agent_id
            acct = ledgers[aid].snapshot(mid_series[-1])
            metrics[aid] = self._compute_metrics(
                aid=aid,
                acct=acct,
                max_drawdown=ledgers[aid].max_drawdown,
                pnl_series=pnl_hist[aid],
                inv_series=inv_hist[aid],
                vpin_series=vpin_hist[aid],
                spread_series=spread_hist[aid],
                latencies_ns=latencies_ns[aid],
                fills=fill_records[aid],
                mid_series=mid_series,
                violations=violations[aid],
            )

        return SimulationRunResult(
            scenario_name=scenario.name,
            steps=scenario.steps,
            seed=seed,
            total_market_trades=total_trades,
            mid_series=mid_series,
            metrics_by_agent=metrics,
        )

    @staticmethod
    def _record_trade(
        trade: Trade,
        ledgers: Dict[str, AccountLedger],
        fill_records: Dict[str, List[tuple[int, Side, float, int]]],
    ) -> None:
        if trade.maker_agent_id in ledgers:
            ledgers[trade.maker_agent_id].apply_trade(trade)
            fill_records[trade.maker_agent_id].append(
                (trade.step, trade.aggressor_side.opposite, trade.price, trade.qty)
            )
        if trade.taker_agent_id in ledgers:
            ledgers[trade.taker_agent_id].apply_trade(trade)

    @staticmethod
    def _compute_metrics(
        *,
        aid: str,
        acct: AccountState,
        max_drawdown: float,
        pnl_series: List[float],
        inv_series: List[int],
        vpin_series: List[float],
        spread_series: List[int],
        latencies_ns: List[int],
        fills: List[tuple[int, Side, float, int]],
        mid_series: List[float],
        violations: int,
    ) -> AgentMetrics:
        arr_pnl = np.asarray(pnl_series, dtype=np.float64)
        diffs = np.diff(arr_pnl, prepend=0.0)
        mean_r = float(np.mean(diffs))
        std_r = float(np.std(diffs))
        downside = diffs[diffs < 0.0]
        down_std = float(np.sqrt(np.mean(downside * downside))) if downside.size > 0 else 0.0

        # Annualize on ~252 trading sessions of 1200 steps (or sqrt(N) session Sharpe)
        scale = math.sqrt(len(diffs))
        sharpe = (mean_r / std_r) * scale if std_r > 1e-12 else 0.0
        sortino = (mean_r / down_std) * scale if down_std > 1e-12 else 0.0
        calmar = acct.mark_to_market_pnl / max(1.0, max_drawdown)

        arr_inv = np.asarray(inv_series, dtype=np.float64)
        max_abs_inv = int(np.max(np.abs(arr_inv))) if arr_inv.size else 0
        rms_inv = float(np.sqrt(np.mean(arr_inv * arr_inv))) if arr_inv.size else 0.0

        # Average 3-step post-fill markout (positive = clean spread capture, negative = sniped)
        markouts: List[float] = []
        n_steps = len(mid_series)
        for f_step, f_side, f_price, f_qty in fills:
            horizon_idx = min(n_steps - 1, f_step + 3)
            edge = float(f_side) * (mid_series[horizon_idx] - f_price)
            markouts.extend([edge] * f_qty)
        avg_markout_3 = float(np.mean(markouts)) if markouts else 0.0

        lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1_000.0
        p50 = float(np.percentile(lat_us, 50)) if lat_us.size else 0.0
        p95 = float(np.percentile(lat_us, 95)) if lat_us.size else 0.0
        p99 = float(np.percentile(lat_us, 99)) if lat_us.size else 0.0

        return AgentMetrics(
            agent_id=aid,
            final_pnl=acct.mark_to_market_pnl,
            realized_pnl=acct.realized_pnl,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown=max_drawdown,
            max_abs_inventory=max_abs_inv,
            rms_inventory=rms_inv,
            volume_traded=acct.volume_traded,
            maker_fills=acct.maker_fills,
            avg_markout_3=avg_markout_3,
            p50_latency_us=p50,
            p95_latency_us=p95,
            p99_latency_us=p99,
            invariant_violations=violations,
            pnl_series=pnl_series,
            inventory_series=inv_series,
            vpin_series=vpin_series,
            spread_series=spread_series,
        )
