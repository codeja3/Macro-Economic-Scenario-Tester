# SPEC.md: Technical Specification for MEST

This document is the ultimate source of truth for the architectural design, API contracts, data schemas, and implementation plan for the **Macro-Economic Scenario Tester (MEST)**.

---

## 1. System Architecture Overview

MEST is a decoupled, three-tier, local-first analytical application.

```mermaid
graph TD
    UI[NiceGUI Frontend App] -->|User Settings & Params| Core[Polars Data Engine & Solver]
    Core -->|Simulation Matrices & Percentiles| Stats[Statistical Summary JSON]
    Stats -->|JSON Payload| Orchestrator[Async Ollama httpx Orchestration]
    Orchestrator -->|simulate_what_if Tool Calls| Core
    UI -->|Interactive Prompt & RAM History| Orchestrator
    Orchestrator -->|Async Streamed CoT + SR + What-If + Answer| UI
```

### Module Structure
```text
src/mest/
│
├── core/
│   ├── __init__.py
│   ├── cashflows.py         # Structured CashFlowEvent model & vectorized monthly cash-flow builders
│   ├── crises.py            # Named historical crisis catalog & single-cohort replay overlays
│   ├── data_loader.py       # Historical CPI, S&P 500, 10-Yr Treasury ingestion & validation
│   ├── diagnostics.py       # Sensitivity Tornado scanner & Year-by-Year Cash-Flow Ledger + CSV export
│   ├── simulator.py         # Vectorized Monte Carlo, block bootstrap, rolling cohorts, guardrails & percentiles
│   └── solver.py            # Binary-search safe monthly spending solver
│
├── llm/
│   ├── __init__.py
│   ├── classifier.py        # Deterministic scenario categorization
│   └── orchestrator.py      # Sync & native async httpx /api/chat, What-If tools, CoT/SR streaming
│
└── ui/
    ├── __init__.py
    ├── app.py               # NiceGUI entrypoint (`uv run mest`), airy light theme, offline CSS
    ├── state.py             # Per-client RAM-only AppState + LRU simulation & TTL Ollama caches
    ├── charts.py            # Pure-Python Plotly figure builders (fan chart & 100 sample paths)
    └── components/
        ├── __init__.py
        ├── sidebar.py       # Left drawer sliders, 3-mode selector, filtered Ollama model dropdown
        ├── metrics.py       # 5 KPI cards + rolling-cohort worst/best banner
        ├── planning.py      # Multi-stream Cash-Flow Timeline + Dynamic Spending Guardrails cards
        ├── diagnostics.py   # Sensitivity Tornado chart + Year-by-Year Cash-Flow Ledger & CSV download
        ├── workbench.py     # Safe Monthly Spending Solver + Side-by-Side Scenario Comparison
        └── analyst.py       # Baseline narrative + live async streaming CoT/SR/Tool-calling chat frame

tests/                       # Pytest suite
├── conftest.py
├── test_core.py
├── test_llm.py
├── test_ui.py
├── test_ui_state_charts.py
├── test_scripts.py
└── test_integration.py
```

---

## 2. Core Data Engine Specification (Polars)

The data engine must run purely in memory using vectorized `polars` operations.

### 2.1. Historical Data Schema
Historical data is stored locally in `data/historical_regimes.csv`.
```csv
date,sp500_tr_return,cpi_index,treasury_10yr_yield
1928-01-01,0.012,-0.001,0.035
...
```
* **Date**: Format `YYYY-MM-DD` (strictly valid ISO date, unique, and chronologically sorted)
* **sp500_tr_return**: S&P 500 Total Return (monthly fractional rate; must be finite and $> -1.0$)
* **cpi_index**: Consumer Price Index monthly fractional inflation change (must be finite and $> -1.0$)
* **treasury_10yr_yield**: Annualized yield of 10-Year Treasury bonds (must be finite and $> -1.0$; converted to monthly constant-maturity 10-Year Treasury total returns via `compute_treasury_10yr_total_returns` combining monthly coupon income with exact semiannual duration/convexity price changes)

#### Data Loader Integrity Contract (`load_historical_data`)
- Must reject missing files, empty/header-only CSVs, missing required columns, null/`NaN`/`Inf` values, invalid `YYYY-MM-DD` dates, duplicate or unsorted dates, and returns/yields/CPI $\le -1.0$ by raising `DataLoaderError` (preserving original exception cause via `raise ... from e`).
- Numeric columns parsed as integer (`Int64`/`Int32`) or `Float32` must be safely coerced to `Float64`; non-numeric strings must raise `DataLoaderError`.

### 2.2. Monte Carlo Simulator Contract

#### Input Parameters (`SimulationConfig` dataclass)
```python
from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class SimulationConfig:
    starting_principal: float
    monthly_withdrawal: float                  # Baseline real monthly spending ($) before cash-flow events
    simulation_duration_months: int            # Range: 60 - 360
    simulation_mode: Literal["stochastic", "historical_bootstrap", "historical_rolling"]
    mean_return_annual: float                  # Arithmetic nominal annual mean (stochastic mode; > -1.0)
    volatility_annual: float                   # Annual log-return volatility (stochastic mode; >= 0.0)
    inflation_annual: float                    # Annual inflation rate (stochastic mode; > -1.0)
    seed: int = 42
    num_paths: int = 10000
    equity_weight: float = 0.60                # S&P 500 weight in historical modes (0.0 - 1.0); bond weight = 1 - equity_weight
    bootstrap_block_size_months: int = 12      # Contiguous block length (1 - 60 months) for historical_bootstrap
    cash_flows: tuple[CashFlowEvent, ...] = () # Optional multi-stream incomes/expenses & lumpy events
    guardrail_enabled: bool = False            # Enable Guyton-Klinger drawdown spending guardrails
    guardrail_drawdown_threshold: float = 0.20 # Trigger cut when real balance < (1 - threshold) * starting_principal (0.05 - 0.80)
    guardrail_withdrawal_cut: float = 0.10     # Fractional reduction to base withdrawal while triggered (0.0 - 0.50)
    annual_fee_rate: float = 0.0               # Annual portfolio expense ratio / advisory fee drag (0.0 - 0.05)
```

#### Fail-Fast Validation Contract (`SimulationConfig.__post_init__` & `run_simulation`)
- All float inputs must be finite (`math.isfinite`).
- `starting_principal >= 0.0`, `monthly_withdrawal >= 0.0`.
- `60 <= simulation_duration_months <= 360`.
- `num_paths >= 1`.
- `volatility_annual >= 0.0`, `mean_return_annual > -1.0`, `inflation_annual > -1.0`.
- `0.0 <= equity_weight <= 1.0`.
- `1 <= bootstrap_block_size_months <= 60`.
- `0.05 <= guardrail_drawdown_threshold <= 0.80` and `0.0 <= guardrail_withdrawal_cut <= 0.50`.
- `0.0 <= annual_fee_rate <= 0.05`.
- Every `CashFlowEvent` in `cash_flows` must have non-empty `name`, `kind in ("income", "expense")`, finite `monthly_amount > 0.0`, and `1 <= start_month <= end_month`.
- `simulation_mode` must be `"stochastic"`, `"historical_bootstrap"`, or `"historical_rolling"`.
- In historical modes, `historical_df` must be non-empty, contain `sp500_tr_return`, `cpi_index`, and `treasury_10yr_yield`, have no nulls/`NaN`/`Inf`, and have all values $> -1.0$.
- In `"historical_rolling"` mode, `historical_df` must also contain `"date"` and have `height >= simulation_duration_months`.
- Violations raise `ValueError` immediately.

#### Empirical Historical Regime Helper
`compute_historical_regime_stats(historical_df: pl.DataFrame, equity_weight: float = 0.60) -> tuple[float, float, float]` computes empirical annualized portfolio return, annualized volatility, and annualized inflation from `historical_df` so historical modes feed real macroeconomic parameters to `classify_scenario` and the LLM payload.

#### Output Metrics (`SimulationResults` dataclass)
```python
@dataclass(frozen=True)
class SimulationResults:
    success_probability: float                  # Fraction [0.0, 1.0] of paths ending with balance > 0
    median_ending_balance: float                # Real-dollar (today's purchasing power) 50th percentile
    percentile_10th_ending_balance: float       # Real-dollar worst 10% outcome
    percentile_90th_ending_balance: float       # Real-dollar best 10% outcome
    average_failure_month: float                # Average first month at which balance hit 0 (failed paths only; 0.0 if none)
    monthly_paths: dict[str, list[float]]       # First <=100 paths + "month" index for UI rendering
    monthly_percentiles: dict[str, list[float]] = field(default_factory=dict)  # month, p10, p25, p50, p75, p90 across all paths
    worst_cohort_start_date: str | None = None  # Populated in historical_rolling mode
    best_cohort_start_date: str | None = None   # Populated in historical_rolling mode
    num_evaluated_paths: int = 0                # Actual number of simulated/historical paths evaluated
    average_spending_cut_pct: float = 0.0       # Mean % reduction in base withdrawal from guardrails (0.0 when disabled)
    pct_paths_guardrail_triggered: float = 0.0  # Fraction [0.0, 1.0] of paths triggering guardrails at least once
```

#### Simulation Engine Algorithm (Real-Return Deflation)
All withdrawals and resulting portfolio balances are expressed in **today's real dollars** (purchasing-power adjusted). For each path $p \in [1, N]$ and month $t \in [1, M]$:
1. **Net Monthly Withdrawal ($W_{t, p}$, in real dollars)**:
   Baseline real spending $W_{\text{base}}$ (optionally trimmed by `guardrail_withdrawal_cut` when $0 < S_{t-1} < (1 - \text{threshold}) S_0$) plus any active COLA real `CashFlowEvent`s and inflation-deflated fixed nominal `CashFlowEvent`s:
   $$W_{t, p} = W_{\text{base}, t, p} + \text{real\_cf}_t + \frac{\text{nominal\_cf}_t}{\prod_{k=1}^{t}(1 + \pi_{k, p})}$$
2. **Monthly Nominal Return ($R_{\text{nom}, t}$) & Monthly Inflation ($\pi_t$)**:
   - In `stochastic` mode:
     $$\sigma_{\text{monthly}} = \frac{\sigma_{\text{annual}}}{\sqrt{12}}, \quad \mu_{\text{monthly}} = \frac{\ln(1 + \mu_{\text{annual}}) - \frac{1}{2}\sigma_{\text{annual}}^2}{12}$$
     $$Z_t \sim \mathcal{N}(\mu_{\text{monthly}}, \sigma_{\text{monthly}}^2), \quad R_{\text{nom}, t} = e^{Z_t} - 1$$
     $$\pi_t = (1 + \pi_{\text{annual}})^{1/12} - 1$$
     *(Ensures the expected annual compound factor $E[\prod_{t=1}^{12}(1 + R_{\text{nom}, t})] = 1 + \mu_{\text{annual}}$.)*
   - In `historical_bootstrap` mode (Circular Block Bootstrap):
     Paired monthly real returns are sampled in contiguous blocks of length $B = \text{bootstrap\_block\_size\_months}$ (wrapping modulo $H$, where $H$ is the number of historical rows) and concatenated to length $M$, preserving multi-month market regimes and inflation waves ($B = 1$ recovers i.i.d. single-month sampling). The 10-Year Treasury component uses **constant-maturity bond total return** (`compute_treasury_10yr_total_returns`) combining monthly coupon income ($y_{k-1}/12$) with exact semiannual bond price change over remaining maturity $T' = 10 - \frac{1}{12}$ years ($N' = 2T'$) as yields move from $y_{k-1}$ to $y_k$:
     $$P_{\text{end}, k} = \begin{cases}
     \frac{y_{k-1}}{y_k}\left(1 - \left(1 + \frac{y_k}{2}\right)^{-2T'}\right) + \left(1 + \frac{y_k}{2}\right)^{-2T'} & y_k \ne 0 \\
     1 + y_{k-1} T' & y_k = 0
     \end{cases}$$
     $$r_{\text{bond}, k} = \frac{y_{k-1}}{12} + (P_{\text{end}, k} - 1), \quad R_{\text{nom}, k} = w_e \cdot r_{\text{sp500}, k} + (1 - w_e) \cdot r_{\text{bond}, k}, \quad \pi_k = \text{cpi\_index}_k$$
   - In `historical_rolling` mode (Rolling Historical Cohorts):
     Evaluates all $K = H - M + 1$ actual contiguous historical cohorts of length $M$ months in `historical_df`, recording `worst_cohort_start_date` and `best_cohort_start_date`.
3. **Net Real Monthly Return ($R_{\text{real}, t}$, after Inflation & Annual Fee Drag $f$)**:
   $$R_{\text{real}, t} = \frac{1 + R_{\text{nom}, t}}{1 + \pi_t} \cdot (1 - f)^{1/12} - 1$$
4. **Monthly Balance ($S_t$, in real dollars)**:
   $$S_t = \max\bigl(0, (S_{t-1} - W_t) \times (1 + R_{\text{real}, t})\bigr)$$
   *Note: Withdrawals occur at the start of the month, and real growth applies to the remaining balance. NumPy return arrays must be passed directly into Polars without Python `.tolist()` boxing.*

### 2.3. Safe Monthly Spending Solver Contract (`src/mest/core/solver.py`)
```python
@dataclass(frozen=True)
class SolverResult:
    max_monthly_withdrawal: float
    achieved_success_probability: float
    target_success_probability: float
    iterations: int
    feasible: bool
```
`solve_safe_monthly_withdrawal(config, target_success=0.90, historical_df=None, tolerance=50.0, max_iterations=20) -> SolverResult` performs deterministic binary search over `monthly_withdrawal` in `[0.0, upper_bound]` (holding `seed`, `cash_flows`, `guardrail_*`, and all other parameters constant) to find the maximum baseline real monthly spending achieving `success_probability >= target_success`. If even `$0` base withdrawal fails to achieve `target_success` (e.g., due to large fixed expense events), `feasible=False` and `max_monthly_withdrawal=0.0`.

### 2.4. Multi-Stream Cash Flows & Named Historical Crisis Overlays (`cashflows.py`, `crises.py`)
- **`CashFlowEvent` (`src/mest/core/cashflows.py`)**: Frozen dataclass with `name`, `kind` (`"income" | "expense"`), `monthly_amount > 0`, `1 <= start_month <= end_month` (where `start_month == end_month` models a one-time lump sum), and `inflation_adjusted: bool = True`. Nominal (non-COLA) events are deflated along each simulated path by cumulative monthly inflation $\prod_{k=1}^{t}(1 + \pi_k)$.
- **Dynamic Spending Guardrails**: When `guardrail_enabled=True`, whenever a path's real balance at the start of month $t$ is strictly below `(1 - guardrail_drawdown_threshold) * starting_principal` (and $> 0$), that month's base portfolio withdrawal is trimmed by `guardrail_withdrawal_cut`, automatically restoring when balance recovers above the floor. Named `CashFlowEvent` items are not altered by guardrails.
- **Named Historical Crisis Overlays (`src/mest/core/crises.py`)**: Curated catalog of iconic U.S. historical market regimes (`1929_depression`, `1966_stagflation`, `1973_oil_shock`, `2000_dotcom`, `2008_gfc`). `run_crisis_overlays(config, historical_df, crisis_ids)` replays the exact user plan (withdrawals, cash flows, guardrails, equity weight, CPI deflation) starting on each crisis date up to `min(simulation_duration_months, available_months)` and returns `list[CrisisOverlayResult]` for direct overlay on the Plotly Percentile Fan Chart.
- **Opt-In Local Plan JSON (`AppState.to_plan_dict` / `from_plan_dict`)**: Schema-versioned (`schema_version = 1`) pure-Python JSON serialization allowing users to export/import plans locally via browser download/upload while keeping live session state strictly in RAM.

### 2.5. Diagnostics & Cash-Flow Ledger (`src/mest/core/diagnostics.py`)
- **Sensitivity Tornado (`run_sensitivity_scan`)**: Runs common-random-number (shared-seed) ±1-step perturbations across Base Monthly Spending, Starting Principal, Annual Fee / ER, Planning Horizon, plus mode-specific levers (Return / Inflation / Volatility in stochastic mode; Equity Allocation / Block Size in historical modes). Returns `SensitivityScanResult` with `SensitivityBar` entries sorted descending by `impact_spread_pp` (percentage-point swing in survival probability).
- **Year-by-Year Cash-Flow Ledger (`build_annual_ledger`, `ledger_to_csv`)**: Aggregates `SimulationResults.monthly_percentiles` and `SimulationConfig` into `list[AnnualLedgerRow]` (Year 1..$Y$ with Beginning P50, Ending P50/P10/P90, Planned Base Spending, Scheduled Incomes, Scheduled Expenses, Net Planned Withdrawal, and Implied P50 Growth) with one-click RFC-4180 CSV export.

---

## 3. Orchestration & LLM Integration (Ollama)

All qualitative explanations must go through a local Ollama instance running the specified model (e.g., `llama3` or `mistral`).

### 3.1. Deterministic Narrative Classification
To anchor the LLM prompt and avoid hallucinations of macroeconomic regimes:
```python
def classify_scenario(mean_return: float, volatility: float, inflation: float) -> str:
    """Classifies user parameters into a regime name.

    Raises:
        ValueError: If any input is non-finite (NaN/Inf) or volatility < 0.
    """
    # Logic:
    # - return < 0.04 and inflation > 0.04 -> "Stagflation"
    # - return > 0.10 and inflation < 0.02 -> "Disinflationary Growth"
    # - volatility > 0.20 -> "High Volatility Stress Scenario"
    # - return < 0.0 -> "Severe Market Downturn"
    # - Else -> "Mixed Custom Scenario"
```

### 3.2. Cognitive Architecture reasoning loop
1. **Decomposed Query Parser**: If the user query is $> 50$ words:
   - LLM splits the query into structured sub-questions.
   - Parser extracts only valid numbered/bullet items (`^\s*(?:\d+[.)]|[-*•])\s+(.+)$`), strips prefixes, skips empty items, and ignores prose lines starting with numbers (e.g., `"2026 outlook"`).
   - Each sub-question is processed individually.
2. **Chain of Thought (CoT)**:
   - System prompts LLM to output step-by-step mathematical and financial deductions inside a `<thought>` block.
3. **Self-Reflection (SR)**:
   - LLM reviews its `<thought>` block for economic fallacies, contradictions, or arithmetic errors, outputting corrections in a `<reflection>` block.
4. **Chunk-Invariant Streaming XML Parser, `/api/chat`, & Local What-If Tool Calling**:
   - `parse_tokens` must loop over the buffer selecting the **earliest-occurring** tag (`<thought>`, `</thought>`, `<reflection>`, `</reflection>`, `<response>`, `</response>`) and drain all remaining tags at EOF so output is invariant to arbitrary chunk boundaries and raw tags never leak.
   - `stream_cot_sr` uses Ollama's structured `/api/chat` endpoint (`messages=[system, *chat_history, user]`), wraps `requests.post(..., stream=True)` in a `with` context manager, handles mid-stream `requests.RequestException` gracefully, logs malformed JSON lines via `loguru`, and streams Ollama's native `"thinking"` JSON field (`chunk["message"]["thinking"]` or `chunk["thinking"]`) directly into `"thought"` chunks alongside XML-parsed `"content"`/`"response"` tokens.
   - **Local Polars Tool Calling (`simulate_what_if`, `solve_safe_monthly_withdrawal`, `run_sensitivity_scan`)**: When `base_config` is provided to `generate_analysis_stream` or `astream_analysis`, Ollama is offered three deterministic local Polars tools: (1) `simulate_what_if` (parameter override deltas), (2) `solve_safe_monthly_withdrawal` (exact binary-search safe spending for a target success probability), and (3) `run_sensitivity_scan` (ranked Tornado risk levers). Tool results are yielded as `{"type": "tool_result", "content": ...}` chunks and appended as `role: "tool"` messages for grounded final responses. If a local model does not support tools (HTTP 400), the orchestrator transparently retries `/api/chat` without `tools`.
   - **Async Streaming (`httpx.AsyncClient`)**: `astream_analysis`, `astream_cot_sr`, `adecompose_query`, and `afetch_ollama_models` provide native non-blocking `asyncio` streaming for NiceGUI without freezing the event loop, while preserving the synchronous `generate_analysis_stream` API for CLI/tests.
   - **Chat Model Filtering**: `filter_chat_models(models: list[str]) -> list[str]` removes embedding-only models (`embed`, `bge-`) from the UI model dropdown when chat-capable models are available.

---

## 4. UI Layer Specification (NiceGUI + Plotly)

- **Framework & Launch**: Built with **NiceGUI** (`uv run mest`, binding locally to `127.0.0.1:8501`) with a clean SRP layout (`app.py`, `state.py`, `charts.py`, and `components/`). Replaces Streamlit and Altair cleanly.
- **Controls (`components/sidebar.py`, `planning.py`, `workbench.py`)**: Left drawer and planning/solver cards pair every slider with a bidirectionally synced fine-precision `ui.number` type-in box (`labeled_slider`) for starting principal, simulation duration, base monthly spending, 3-mode selector (`Monte Carlo Stochastic`, `Historical Bootstrap (Block)`, `Historical Rolling Cohorts`), annual return / volatility / inflation (stochastic), equity weight (historical modes, default 60%), block size (`1–60` months, default `12`, bootstrap mode), annual portfolio fee / expense ratio (`0.00%–2.50%`), guardrails, solver target, number of paths, seed, and cached chat-filtered Ollama model selector.
- **Charts (`charts.py` — Plotly)**:
  - Default **Percentile Fan Chart (`P10–P90` / `P25–P75` / solid blue `P50` median / dotted red `P10`)** built as pure-Python light-theme `plotly.graph_objects.Figure` via `ui.plotly`, with toggle to **100 Sample Paths** (blue surviving vs. red depleted) and clickable **Named Historical Crisis Overlays** (`1929 Depression`, `1966 Stagflation`, `1973 Oil Shock`, `2000 Dot-Com`, `2008 Financial Crisis`).
  - Worst/best historical cohort callout banner in `historical_rolling` mode.
- **Planning & Workbench Features (`components/planning.py`, `components/workbench.py`)**:
  - **Income Streams & Lumpy Events** (COLA or fixed nominal) + **Dynamic Spending Guardrails** (Guyton–Klinger drawdown cuts with live spending-cut readout) + header **Save Plan / Load Plan (`.json`)**.
  - **Safe Monthly Spending Solver**: Target success probability slider + async button running `solve_safe_monthly_withdrawal()` off the event loop via `nicegui.run.io_bound`.
  - **Side-by-Side Scenario Comparison**: RAM-only pinned scenarios (up to 3 per browser client) rendered in a `ui.table` with exact `Delta Success` and `Delta Median` vs. the active scenario.
- **Caching & Paths (`state.py`)**:
  - Pure-Python `functools.lru_cache` keyed on immutable `SimulationConfig` for simulation results + cached CSV loading anchored relative to the package root (CWD-independent).
  - 30-second TTL cache for `afetch_ollama_models()`.
- **Privacy & Rendering**:
  - Strictly zero external network calls (no remote Google Fonts or CDN imports; NiceGUI serves Vue/Quasar/Plotly bundles locally).
  - Pure Polars data transformations (no Pandas in UI).
  - Full active macro parameters (`mean_return_annual`, `volatility_annual`, `inflation_annual`, `equity_weight`, `bootstrap_block_size_months`, rolling extremes) passed in `stats_payload`.
- **UI Layout & Multi-Tab Workspace (`app.py`, `components/diagnostics.py`, `components/analyst.py`)**:
  - Keep the **5 KPI Cards** pinned above a clean 4-tab workspace (`Overview & Trajectory`, `Cash Flows & Guardrails`, `Stress Lab & Ledger`, `AI Analyst`) with `keep_alive=True`, plus a persistent frosted-glass `ui.footer()` chat bar that automatically switches to **AI Analyst** when a user sends a question from any tab.
  - Keep per-client conversation memory, pinned scenarios, solver output, and persisted baseline analysis strictly in RAM (discarded on tab close/reload) AND forward baseline + prior turns + `base_config` into `astream_analysis`.
  - Render `tool_result` (verified Polars What-If, Safe-Spend Solver, and Sensitivity Scan cards), live native `"thinking"` status, a discreet **Reasoning** pop-up modal uniting Chain of Thought and Self-Reflection, and decomposed `sub_question` blocks cleanly.

---

## 5. Development Phases

The project is built in ten discrete, incremental phases adhering strictly to SDD/TDD and the Ping-Pong protocol:

### Phase 1: Data Engine & Simulation Core (TDD)
- **Goal**: Implement historical data parsing and the Monte Carlo simulation core.
- **Deliverables**:
  - `data/historical_regimes.csv` containing baseline Shiller/FRED data.
  - `mest/core/data_loader.py` with type-safe loaders.
  - `mest/core/simulator.py` implementing the vectorized Polars simulation.
  - Pytest suite covering all mathematical calculations with $95\%+$ coverage.

### Phase 2: Orchestration Layer & LLM Integration (TDD)
- **Goal**: Build the classification function and Ollama agent reasoning loop (Decomposed + CoT + SR).
- **Deliverables**:
  - `mest/llm/classifier.py` with the deterministic classifier.
  - `mest/llm/orchestrator.py` managing Ollama requests and parsing.
  - Pytest suite mocking Ollama subprocesses/HTTP requests.

### Phase 3: Reactive Frontend (Streamlit)
- **Goal**: Assemble the interactive Streamlit dashboard.
- **Deliverables**:
  - `mest/ui/dashboard.py` with sliders, charts, and streaming chat logs.
  - Caching integration using `@st.cache_data`.

### Phase 4: Integration, Verification & Optimization
- **Goal**: Run end-to-end user checks, optimize simulation times to $<2$ seconds, and finalize documentation.
- **Deliverables**:
  - Fully integrated application script.
  - Updated [MEMORY.md](MEMORY.md).
  - Cleaned up test suite verifying overall performance constraints.

### Phase 5: Audit Remediation & Hardening (SDD/TDD)
- **Goal**: Remediate all mathematical, parser, validation, privacy, UI, script, dependency, and testing defects identified during the independent engineering audit, adhering strictly to SDD/TDD with one atomic commit per bug fix.
- **Deliverables**:
  - Hardened `data_loader.py` (null/NaN/Inf, date format/order/uniqueness, bounds, Int64 coercion, exception chaining).
  - Hardened `simulator.py` (fail-fast validation, unbiased lognormal drift, real-return inflation/CPI deflation, configurable `equity_weight`, empirical bootstrap stats, zero-copy NumPy-to-Polars ingestion, strict typing).
  - Hardened `classifier.py` (finite/non-negative validation) and `orchestrator.py` (chunk-invariant `_XmlStreamParser`, Ollama native `"thinking"` streaming, context-managed HTTP streaming, mid-stream error handling, strict list decomposition, `loguru` logging, multi-turn `chat_history`).
  - Hardened `dashboard.py` (zero external font imports, CWD-independent data path, cached Ollama model list, Polars `.unpivot()`, `width="stretch"`, full macro payload + `equity_weight` slider, unified main-view layout with top-level pinned `st.chat_input`, persisted baseline analysis forwarded to chat, live reasoning status/fallback, clean sub-question rendering) + `tests/test_ui.py` (`AppTest`).
  - Hardened `scripts/download_historical_data.py` (`https://`, drop unused `E`, safe date parsing) + `tests/test_scripts.py`.
  - Clean `pyproject.toml` dependencies, dev group, `ruff`/`mypy` configs, upgraded `uv.lock` passing `pip-audit`, and updated documentation links.

### Phase 6: Pro Analytics Workbench & Quantitative AI Co-Pilot (SDD/TDD)
- **Goal**: Upgrade MEST toward Boldin-grade decision analytics with historical sequence fidelity, quantitative solving/comparison tools, and tool-calling local AI verification.
- **Deliverables**:
  - Circular **Block Bootstrap** (`bootstrap_block_size_months`, default `12`), **Rolling Historical Cohorts** (`historical_rolling` with worst/best cohort start dates), and Polars `monthly_percentiles` (`p10/p25/p50/p75/p90`) in `src/mest/core/simulator.py`.
  - Binary-search **Safe Bridge Withdrawal Solver** (`solve_safe_bridge_withdrawal`) in `src/mest/core/solver.py`.
  - Structured Ollama **`/api/chat`** streaming, local **`simulate_what_if` tool calling** (with graceful fallback for non-tool models), and **`filter_chat_models()`** in `src/mest/llm/orchestrator.py`.
  - Upgraded Streamlit workbench in `src/mest/ui/dashboard.py`: Percentile Fan Chart + Sample Paths toggle, Rolling Cohorts mode & extremes callout, Safe Withdrawal Solver panel, Side-by-Side Scenario Comparison (RAM-only), and verified Polars What-If cards in chat.
  - Full TDD coverage across `test_core.py`, `test_llm.py`, `test_ui.py`, and `test_integration.py` with `ruff`, `mypy --strict`, and `bandit` green.

### Phase 7: NiceGUI + Plotly + Async `httpx` Migration (SDD/TDD)
- **Goal**: Replace Streamlit and Altair cleanly with a modular, airy light-theme NiceGUI + Plotly reactive frontend backed by native `httpx.AsyncClient` Ollama streaming, keeping zero external network calls and 95%+ core engine test coverage.
- **Deliverables**:
  - Modular UI package (`src/mest/ui/app.py`, `state.py`, `charts.py`, `components/{sidebar,metrics,workbench,analyst}.py`) and `uv run mest` CLI script entrypoint.
  - Native async `httpx` streaming (`astream_analysis`, `astream_cot_sr`, `adecompose_query`, `afetch_ollama_models`) in `src/mest/llm/orchestrator.py`.
  - Pure-Python Plotly figure builders (`build_percentile_fan_figure`, `build_sample_paths_figure`) and LRU/TTL caching in `state.py`.
  - Headless NiceGUI `User` UI tests (`tests/test_ui.py`) + unit tests (`tests/test_ui_state_charts.py`), removal of `streamlit`/`altair`/`dashboard.py`, updated docs, and clean `pip-audit` / `ruff` / `mypy` / `bandit` gates.

### Phase 8: Cash-Flow Timeline, Dynamic Guardrails, Crisis Overlays & Local Plan JSON (SDD/TDD)
- **Goal**: Elevate MEST to a personalized pro-grade planning workbench with multi-stream COLA/nominal cash flows, Guyton–Klinger drawdown spending guardrails, named historical crisis overlays on the fan chart, and opt-in local `.json` plan export/import.
- **Deliverables**:
  - `src/mest/core/cashflows.py` (`CashFlowEvent` + vectorized real/nominal monthly cash-flow builders) and guardrail support in `src/mest/core/simulator.py`.
  - `src/mest/core/crises.py` (5 named historical crisis presets + `run_crisis_overlays()`).
  - Crisis overlay traces in `src/mest/ui/charts.py` and schema-versioned `.json` plan export/import in `src/mest/ui/state.py`.
  - Airy light-theme NiceGUI UI components (`src/mest/ui/components/planning.py`, crisis toggles in `app.py`, Save/Load Plan header actions) with full TDD coverage across core, chart, state, and headless NiceGUI tests.

### Phase 9: Bond Total-Return Math, Expense-Ratio Fee Drag & Refreshed 2024–2026 Data (SDD/TDD)
- **Goal**: Close the three highest-impact quantitative accuracy gaps in MEST's core math and dataset.
- **Deliverables**:
  - Exact constant-maturity 10-Year Treasury total-return calculation (`compute_treasury_10yr_total_returns`) capturing coupon income plus semiannual duration/convexity price moves across historical modes, empirical regime stats, and named crisis overlays.
  - Configurable `annual_fee_rate` (`0.00%–5.00%` engine, `0.00%–2.50%` UI slider) compounded monthly as `(1 - f)^(1/12)` across all simulation modes, solver, crises, What-If tool, and `.json` plan serialization.
  - HTTPS discovery via `https://shillerdata.com/` in `scripts/download_historical_data.py` and refreshed `data/historical_regimes.csv` covering `1871-02-01` through `2026-09-01`.

### Phase 10: Diagnostics Suite, Multi-Tab Workspace & Upgraded AI Analyst Tools (SDD/TDD)
- **Goal**: Upgrade MEST into an auditable multi-view analytical workstation with Sensitivity Tornado diagnostics, a Year-by-Year Cash-Flow Ledger with CSV export, and solver + sensitivity Polars tools for the local Ollama AI Analyst.
- **Deliverables**:
  - `src/mest/core/diagnostics.py` (`run_sensitivity_scan`, `build_annual_ledger`, `ledger_to_csv`) with TDD tests in `tests/test_diagnostics.py`.
  - `solve_safe_monthly_withdrawal` and `run_sensitivity_scan` deterministic Polars tool schemas & executors in `src/mest/llm/orchestrator.py` with sync & async TDD tests.
  - `build_sensitivity_tornado_figure` in `src/mest/ui/charts.py`, `src/mest/ui/components/diagnostics.py` (Stress Lab & Ledger tab), and 4-tab NiceGUI workspace navigation in `src/mest/ui/app.py` with headless NiceGUI `User` tests.

---

## 6. Verification and Test Plan

- **Math Engine Tests**: Validate 100% success at `$0` withdrawals, 0% success on month-1 depletion, statistical lognormal mean accuracy, inflation/CPI sensitivity, configurable `equity_weight`, block bootstrap, rolling historical cohorts, solver convergence, fail-fast validation, and `< 2s` runtime SLA for 10,000 × 360 paths.
- **Regime Tests**: Ensure the classifier returns the correct string for border values and rejects `NaN`/`Inf`/negative volatility.
- **Orchestrator & Mock Tests**: Verify offline socket/DNS blocking, chunk-invariant `parse_tokens` (including Hypothesis property tests), sync & async `httpx` streaming, HTTP response closing, mid-stream error recovery, What-If tool calling + fallback, list decomposition, and multi-turn `chat_history` forwarding.
- **UI & Script Tests**: Unit tests for `state.py` & Plotly `charts.py`, headless NiceGUI `User` tests for `app.py` (all 3 modes, chart toggle, solver, scenario comparison, async chat + What-If cards, CWD safety, zero external URLs), and unit tests for `download_historical_data.py`.
- **Static & Security Gates**: `pytest --cov`, `ruff check`, `mypy --strict`, `bandit`, `deptry`, and `pip-audit` against frozen `uv.lock`.
