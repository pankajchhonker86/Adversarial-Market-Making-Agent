"""Terminal summary formatter and self-contained HTML+SVG telemetry dashboard."""

from __future__ import annotations

import html
import os
from typing import Dict, List, Sequence

from .simulator import AgentMetrics, SimulationRunResult


def format_terminal_table(title: str, rows: Sequence[AgentMetrics]) -> str:
    """Format a clean ASCII performance comparison table for stdout."""
    lines = [
        f"\n=== {title} ===",
        f"{'Agent':<18} {'PnL':>9} {'Sharpe':>7} {'MaxDD':>8} {'Max|q|':>7} {'Markout':>8} {'p50(us)':>8} {'p99(us)':>8} {'InvBr':>6}",
        "-" * 88,
    ]
    for m in rows:
        lines.append(
            f"{m.agent_id:<18} "
            f"{m.final_pnl:>9.2f} "
            f"{m.sharpe_ratio:>7.2f} "
            f"{m.max_drawdown:>8.2f} "
            f"{m.max_abs_inventory:>7d} "
            f"{m.avg_markout_3:>8.4f} "
            f"{m.p50_latency_us:>8.2f} "
            f"{m.p99_latency_us:>8.2f} "
            f"{m.invariant_violations:>6d}"
        )
    return "\n".join(lines)


def _svg_polyline_chart(
    series_map: Dict[str, List[float]],
    colors: Dict[str, str],
    title: str,
    width: int = 560,
    height: int = 210,
) -> str:
    """Render a dependency-free inline SVG line chart."""
    pad_l, pad_r, pad_t, pad_b = 52, 16, 28, 24
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [v for vals in series_map.values() for v in vals]
    if not all_vals:
        return ""
    v_min = min(all_vals)
    v_max = max(all_vals)
    if abs(v_max - v_min) < 1e-9:
        v_max = v_min + 1.0

    def map_x(idx: int, n: int) -> float:
        return pad_l + (idx / max(1, n - 1)) * plot_w

    def map_y(val: float) -> float:
        return pad_t + plot_h - ((val - v_min) / (v_max - v_min)) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#0f172a;border-radius:8px;border:1px solid #1e293b;">',
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-family="monospace">{html.escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1"/>',
        f'<text x="4" y="{pad_t + 10}" fill="#94a3b8" font-size="10" font-family="monospace">{v_max:.1f}</text>',
        f'<text x="4" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10" font-family="monospace">{v_min:.1f}</text>',
    ]

    if v_min < 0.0 < v_max:
        y0 = map_y(0.0)
        parts.append(
            f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{pad_l + plot_w}" y2="{y0:.1f}" '
            f'stroke="#475569" stroke-dasharray="4 4" stroke-width="1"/>'
        )

    for name, vals in series_map.items():
        if not vals:
            continue
        stride = max(1, len(vals) // 180)
        sampled = vals[::stride]
        n = len(sampled)
        pts = " ".join(f"{map_x(i, n):.1f},{map_y(v):.1f}" for i, v in enumerate(sampled))
        color = colors.get(name, "#38bdf8")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_dashboard(
    tournament_runs: Sequence[SimulationRunResult],
    output_path: str,
) -> str:
    """Write a self-contained HTML+SVG tournament telemetry dashboard."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    colors = {
        "mm_adversarial": "#22c55e",
        "mm_as": "#38bdf8",
        "mm_naive": "#f97316",
    }

    sections: List[str] = []
    for run in tournament_runs:
        pnl_chart = _svg_polyline_chart(
            {aid: m.pnl_series for aid, m in run.metrics_by_agent.items()},
            colors,
            f"{run.scenario_name} — Cumulative PnL",
        )
        inv_chart = _svg_polyline_chart(
            {aid: [float(x) for x in m.inventory_series] for aid, m in run.metrics_by_agent.items()},
            colors,
            f"{run.scenario_name} — Inventory Trajectory (|q| <= 80)",
        )
        vpin_chart = ""
        if "mm_adversarial" in run.metrics_by_agent:
            vpin_chart = _svg_polyline_chart(
                {"VPIN": run.metrics_by_agent["mm_adversarial"].vpin_series},
                {"VPIN": "#eab308"},
                f"{run.scenario_name} — Online VPIN Toxicity",
            )

        rows_html = []
        for m in sorted(run.metrics_by_agent.values(), key=lambda x: x.final_pnl, reverse=True):
            c = colors.get(m.agent_id, "#e2e8f0")
            rows_html.append(
                f"<tr>"
                f"<td style='color:{c};font-weight:bold'>{html.escape(m.agent_id)}</td>"
                f"<td>{m.final_pnl:.2f}</td>"
                f"<td>{m.sharpe_ratio:.2f}</td>"
                f"<td>{m.max_drawdown:.2f}</td>"
                f"<td>{m.max_abs_inventory}</td>"
                f"<td>{m.avg_markout_3:.4f}</td>"
                f"<td>{m.p50_latency_us:.2f} us</td>"
                f"<td>{m.p99_latency_us:.2f} us</td>"
                f"<td>{m.invariant_violations}</td>"
                f"</tr>"
            )

        sections.append(
            f"""
            <section class="card">
              <h2>{html.escape(run.scenario_name)} (seed={run.seed}, steps={run.steps}, trades={run.total_market_trades})</h2>
              <table>
                <thead>
                  <tr>
                    <th>Agent</th><th>Net PnL</th><th>Sharpe</th><th>Max DD</th>
                    <th>Max |q|</th><th>3-Step Markout</th><th>p50 Latency</th><th>p99 Latency</th><th>Violations</th>
                  </tr>
                </thead>
                <tbody>{''.join(rows_html)}</tbody>
              </table>
              <div class="charts">{pnl_chart}{inv_chart}{vpin_chart}</div>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Adversarial Market-Making Agent — Tournament Telemetry</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:24px; }}
    h1 {{ margin-bottom:4px; color:#f8fafc; }}
    .sub {{ color:#94a3b8; margin-bottom:20px; font-size:14px; }}
    .legend {{ display:flex; gap:18px; margin-bottom:20px; font-family:monospace; font-size:13px; }}
    .card {{ background:#0b1120; border:1px solid #1e293b; border-radius:12px; padding:18px; margin-bottom:24px; }}
    h2 {{ margin-top:0; font-size:17px; color:#f1f5f9; }}
    table {{ width:100%; border-collapse:collapse; margin-bottom:16px; font-family:monospace; font-size:13px; }}
    th, td {{ border-bottom:1px solid #1e293b; padding:8px 10px; text-align:right; }}
    th:first-child, td:first-child {{ text-align:left; }}
    th {{ color:#94a3b8; font-weight:600; }}
    .charts {{ display:flex; flex-wrap:wrap; gap:14px; }}
  </style>
</head>
<body>
  <h1>Adversarial Market-Making Agent — Head-to-Head Tournament Dashboard</h1>
  <div class="sub">Yubi Engineering Campus Challenge (Problem 3) | Pure-SVG Offline Telemetry</div>
  <div class="legend">
    <span style="color:#22c55e">&#9632; mm_adversarial (Ours)</span>
    <span style="color:#38bdf8">&#9632; mm_as (Avellaneda-Stoikov)</span>
    <span style="color:#f97316">&#9632; mm_naive (Symmetric Baseline)</span>
    <span style="color:#eab308">&#9632; Online VPIN</span>
  </div>
  {''.join(sections)}
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return output_path
