**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Pankaj Chhonker
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/pankajchhonker86/Adversarial-Market-Making-Agent
**Target Commit Hash:** [See frozen submission commit via `git rev-parse HEAD`]

---

### 1. Problem Definition
Automated market makers earn bid-ask spread on uninformed flow but face **adverse selection**: informed snipers pick off stale quotes after fundamental jumps, spoofers layer fake depth to bias fair-value models, and directional cascades trap inventory. We engineer a deterministic, low-latency market-making agent that maximizes risk-adjusted spread capture while enforcing hard inventory, spread, and accounting invariants under toxic flow.

### 2. Solution Approach with Usecase
**Step-by-Step User Flow:**
1. Run `make run` or `docker run` to verify all unit/invariant tests and execute the multi-regime evaluation suite.
2. Each tick streams a causal L2 `BookSnapshot` plus public trade/cancel volume to `AdversarialMarketMaker`.
3. `ToxicityEstimator` updates VPIN, anti-spoofing depth imbalance, EWMA volatility/jump z-scores, and post-fill markouts.
4. The quoting engine computes asymmetric quotes and `RiskGuardrail` clamps sizes/prices before `POST_ONLY` submission.
5. `MarketSimulator` emits per-regime metrics and an offline SVG dashboard (`reports/tournament_dashboard.html`).

**Decision Trade-off & Rationale:** Decoupling `RiskGuardrail` from strategy alpha adds ~2 us/tick over inline checks, but guarantees zero invariant breaches regardless of numerical anomalies or extreme shocks.

### 3. User Interface Design
Provides formatted CLI comparison tables (`src/report.py`) and a self-contained HTML+SVG dashboard (`reports/tournament_dashboard.html`) visualizing cumulative PnL, bounded inventory trajectories, and VPIN toxicity spikes across tournament regimes.

### 4. System Architecture & Technical Approach
- **Matching Engine (`src/lob.py`):** Integer-tick (`tick_size=0.01`) price-time priority Limit Order Book using `bisect`-sorted price ladders and `deque` FIFO queues ($O(1)$ best-price access, zero float-matching drift), `POST_ONLY` enforcement, and Cancel-Resting Self-Trade Prevention (STP).
- **Toxicity & Anti-Spoofing (`src/toxicity.py`):** $O(1)$-amortized causal signals: volume-bucketed VPIN, cancel-to-fill discounted book imbalance (`spoof_score`), dual-EWMA volatility and jump z-score, and 3-step post-fill markouts.
- **Mathematical Formulation (`src/mm_agent.py`):** Spoof-resistant fair value $\hat{m}_t$ drives nonlinear risk aversion $\gamma_{\text{eff}}(t)=\gamma_0(1+4.5(q_t/Q_{\max})^2)(1+2.4\text{Tox}_t)$ and reservation price $r_t=\hat{m}_t-q_t\gamma_{\text{eff}}\sigma_t^2\tau$. Glosten-Milgrom asymmetric half-spreads widen on the threatened or inventory-increasing side while keeping the unwind side tight to prevent inventory lock-in.
- **Runtime Primitives:** Slotted dataclasses (`slots=True`) and pure-Python `math` avoid per-tick `numpy` allocation overhead; `numpy==2.2.4` computes batch analytics.

### 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants (`src/risk.py`):** Hard inventory headroom (`|q_t+bid_qty| <= Q_max`, `|q_t-ask_qty| <= Q_max`), positive non-crossing quotes (`1 <= bid_ticks < ask_ticks`, spread $\ge 2$ ticks), zero self-trades, exact accounting ($\text{NAV}_t=c_t+q_t m_t$), and a 5-state circuit breaker (`NORMAL` $\to$ `CAUTIOUS` $\to$ `DEFENSIVE_WIDEN` $\to$ `LIQUIDATE_ONLY` $\to$ `HALTED`).
- **Edge & Adversarial Tests (`tests/`):** `NaN`/`Inf` injection, crossed-quote sanitization, STP collisions, IOC partial fills, extreme flash-crash stress ($Q_{\max}=25$), bit-exact seeded determinism, and out-of-sample toxic/spoofing tests.

### 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.11.5, `numpy==2.2.4`, `tick_size=0.01`, $Q_{\max}=80$, `base_qty=5`, 1,200 steps/run, 5 out-of-sample seeds (`42, 101, 202, 303, 404`) vs. `AvellanedaStoikovAgent` (AS) and `NaiveMarketMaker` (Naive):
- **Normal Flow (5-seed):** Sharpe **24.91** (18.93 AS / 6.98 Naive); MaxDD **0.87** (1.07 / 5.91).
- **Toxic Storm (5-seed):** Sharpe **4.92** (4.60 AS / 1.38 Naive); MaxDD **2.88** (3.58 / 48.78 — **16.9x** lower than Naive).
- **Spoofing Attack (5-seed):** PnL **61.36**, Sharpe **16.76**, MaxDD **0.90** (vs. AS **39.11**/7.59/1.58; Naive 117.21/5.55/14.26).
- **Flash Crash (5-seed):** PnL **-49.94**, MaxDD **52.86** (vs. Naive **-377.13**, MaxDD **439.03** — **8.3x** capital preservation).
- **Head-to-Head (`seed=42`):** Ranked **#1** in Normal (`+35.87`, Sharpe `14.05`) and Spoofing (`+29.21`, Sharpe `8.56`).
- **10k-Step Stress:** **1.388s** (**7,204 ticks/s**, 25,870 trades, **0** violations); latency **p50=23.9 us**, **p95=32.7 us**, **p99=45.7 us**.

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** `bisect` ladders favor predictable pure-Python simplicity over C-extension B-trees; toxicity tracking adds ~16 us/tick (`23.8 us` vs. `7.1 us` p50) for major tail-risk reduction.
- **10x Bottlenecks & Remediation:** At 10x throughput (~75k+ ticks/s), $O(L)$ `bisect` insertions and Python object churn bottleneck matching. Remediation: migrate ladders to Cython/Rust ring-buffered tick arrays around BBO, pre-allocate order pools, and shard symbols across lock-free SPSC queues.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Google Antigravity IDE (Gemini 4 Hydrogen).
- **Diagnosed Bug & Fix:** Initial AI-drafted agents used dimensionless $\kappa=1.65$ in $\frac{1}{\gamma}\ln(1+\gamma/\kappa)$ with currency-scaled $\sigma$ (`tick_size=0.01`), creating 57.5-tick half-spreads and 0% fill rates. Furthermore, the initial simulator stepped `LatentValueProcess` before MM quoting, leaking jump shocks. Tournament diagnostics caught both; we calibrated $\kappa=85.0\text{ currency}^{-1}$, $\gamma=4.2$, and reordered the loop so quotes rest before latent shocks.
