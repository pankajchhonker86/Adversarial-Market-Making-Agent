# Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem Statement 3: Adversarial Market-Making Agent**

A deterministic, low-latency, toxicity-aware automated market-making engine engineered to capture bid-ask spread on uninformed order flow while defending against informed stale-quote sniping, layering/spoofing attacks, and flash-crash liquidity cascades.

---

## Repository Architecture

```text
Adversarial-Market-Making-Agent/
├── README.md           # Architectural flow, setup, and one-command execution
├── SUBMISSION.md       # Technical defense write-up (<= 800 words, required schema)
├── Dockerfile          # Reproducible containerized build and run definition
├── Makefile            # Single-command local / Docker execution targets
├── pyproject.toml      # Pinned package metadata & pytest configuration
├── requirements.txt    # Strictly pinned dependency lockfile (numpy==2.2.4, pytest==8.3.5)
├── reports/            # Generated JSON metrics and pure-SVG HTML telemetry dashboard
├── src/
│   ├── types.py        # Slotted domain types, integer tick orders, trades, snapshots
│   ├── lob.py          # Price-time priority Limit Order Book with STP & Post-Only
│   ├── toxicity.py     # Online VPIN, anti-spoof OBI, jump z-score, post-fill markout
│   ├── risk.py         # Decoupled hard risk guardrails, circuit breakers, invariant checks
│   ├── mm_agent.py     # AdversarialMarketMaker vs Avellaneda-Stoikov & Naive baselines
│   ├── adversaries.py  # Jump-diffusion fundamental, ToxicSniper, SpoofingAdversary, Sweeper
│   ├── simulator.py    # Deterministic causal LOB simulator & Head-to-Head Tournament Arena
│   ├── benchmark.py    # Multi-seed out-of-sample evaluation & 10k-step latency stress profiler
│   ├── report.py       # Terminal tables and dependency-free pure-SVG HTML dashboard
│   └── main.py         # One-command CLI entrypoint
└── tests/
    ├── test_lob.py         # Unit & edge tests (FIFO priority, Post-Only, IOC, STP)
    ├── test_invariants.py  # Inventory caps, non-crossing, NaN clamping, accounting, determinism
    └── test_adversarial.py # Spoof detection, toxic storm out-of-sample, flash crash, tournament
```

---

## Architectural Execution Flow

1. **Snapshot & Causal Ingestion (`src/lob.py`)**: Each discrete event tick emits an immutable L2 `BookSnapshot` with integer tick prices (`tick_size = 0.01`), recent public trades, and aggregate public bid/ask cancellation volume (strictly causal; zero hidden agent labels).
2. **Online Microstructure Toxicity (`src/toxicity.py`)**: `ToxicityEstimator` updates in $O(1)$ amortized time:
   - Volume-synchronized **VPIN** over rolling fixed-volume buckets.
   - **Anti-Spoofing OBI** discounting deep book levels when public cancel-to-fill ratios spike.
   - **Realized Volatility & Jump-Shock Z-Score** via dual fast/slow EWMA variance.
   - **Post-Fill Adverse Selection Markout** ($\tau = 3$ steps) tracked asymmetrically per side.
3. **Glosten-Milgrom + Avellaneda-Stoikov Quoting (`src/mm_agent.py`)**:
   - Computes a spoof-resistant fair value and nonlinear inventory-skewed reservation price.
   - Applies asymmetric toxicity cushions: widens/throttles the threatened or inventory-increasing side while keeping the inventory-reducing side tight to avoid inventory lock-in during cascades.
4. **Hard Risk Guardrails (`src/risk.py`)**: `RiskGuardrail` decouples safety from alpha, enforcing $|q_t + \text{bid\_qty}| \le Q_{\max}$, $|q_t - \text{ask\_qty}| \le Q_{\max}$, $p_{\text{bid}} < p_{\text{ask}}$, tick-grid alignment, `NaN`/`Inf` fallback clamping, and a 5-state circuit breaker (`NORMAL` $\to$ `CAUTIOUS` $\to$ `DEFENSIVE_WIDEN` $\to$ `LIQUIDATE_ONLY` $\to$ `HALTED`).
5. **Causal Simulator & Tournament Arena (`src/simulator.py`)**: Resting quotes are placed **before** the latent jump shock and adversarial flow execute (preventing lookahead), supporting isolated multi-seed evaluation and live head-to-head competition on a shared LOB.

---

## One-Command Execution Routine

### Local (Python 3.11+, < 15 seconds end-to-end)
```bash
python -m unittest discover -s tests -v && python -m src.main --mode all --seed 42
```

Or using `Makefile`:
```bash
make run
```

### Containerized (Docker)
```bash
docker build -t adversarial-mm-agent:1.0.0 . && docker run --rm adversarial-mm-agent:1.0.0
```

### CLI Options
```bash
python -m src.main --mode tournament --seed 42 --steps 1200   # Head-to-head LOB arena
python -m src.main --mode isolated --seed 42 --steps 1200     # 5-seed out-of-sample evaluation
python -m src.main --mode stress --seed 42 --steps 10000      # 10k-tick throughput & latency stress
```

After running `--mode all`, open `reports/tournament_dashboard.html` in any browser for the offline pure-SVG PnL, inventory, and VPIN telemetry dashboard, and inspect `reports/benchmark_results.json` for full metrics.
