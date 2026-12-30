# SPEC.md: Technical Specification for MEST

This document is the ultimate source of truth for the architectural design, API contracts, data schemas, and implementation plan for the **Macro-Economic Scenario Tester (MEST)**.

---

## 1. System Architecture Overview

MEST is a decoupled, three-tier, local-first analytical application.

```mermaid
graph TD
    UI[Streamlit Frontend App] -->|User Settings & Params| Core[Polars Data Engine]
    Core -->|Monte Carlo Simulation Matrices| Stats[Statistical Summary JSON]
    Stats -->|JSON Payload| Orchestrator[Ollama LLM Orchestration]
    UI -->|Interactive Prompt| Orchestrator
    Orchestrator -->|Asynchronous Streamed CoT + SR + Answer| UI
```

### Module Structure
```text
src/mest/
│
├── core/
│   ├── __init__.py
│   ├── data_loader.py       # Historical CPI, S&P 500, 10-Yr Treasury ingestion & validation
│   └── simulator.py         # Vectorized Monte Carlo and real-dollar decumulation engine
│
├── llm/
│   ├── __init__.py
│   ├── classifier.py        # Deterministic scenario categorization
│   └── orchestrator.py      # Decomposed, CoT, Self-Reflection & chat-aware streaming
│
└── ui/
    └── dashboard.py         # Streamlit frontend

tests/                       # Pytest suite
├── conftest.py
├── test_core.py
├── test_llm.py
├── test_ui.py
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
* **treasury_10yr_yield**: Annualized yield of 10-Year Treasury bonds (must be finite and $> -1.0$; converted to monthly yield as $y_{\text{monthly}} = (1 + y_{\text{annual}})^{1/12} - 1$)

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
    bridge_duration_months: int
    bridge_monthly_withdrawal: float
    post_bridge_monthly_withdrawal: float
    simulation_duration_months: int            # Range: 60 - 360
    simulation_mode: Literal["stochastic", "historical_bootstrap"]
    mean_return_annual: float                  # Arithmetic nominal annual mean (stochastic mode; > -1.0)
    volatility_annual: float                   # Annual log-return volatility (stochastic mode; >= 0.0)
    inflation_annual: float                    # Annual inflation rate (stochastic mode; > -1.0)
    seed: int = 42
    num_paths: int = 10000
    equity_weight: float = 0.60                # S&P 500 weight in historical_bootstrap (0.0 - 1.0); bond weight = 1 - equity_weight
```

#### Fail-Fast Validation Contract (`SimulationConfig.__post_init__` & `run_simulation`)
- All float inputs must be finite (`math.isfinite`).
- `starting_principal >= 0.0`, `bridge_monthly_withdrawal >= 0.0`, `post_bridge_monthly_withdrawal >= 0.0`.
- `60 <= simulation_duration_months <= 360`.
- `0 <= bridge_duration_months <= simulation_duration_months`.
- `num_paths >= 1`.
- `volatility_annual >= 0.0`, `mean_return_annual > -1.0`, `inflation_annual > -1.0`.
- `0.0 <= equity_weight <= 1.0`.
- `simulation_mode` must be `"stochastic"` or `"historical_bootstrap"`.
- In `historical_bootstrap` mode, `historical_df` must be non-empty, contain `sp500_tr_return`, `cpi_index`, and `treasury_10yr_yield`, have no nulls/`NaN`/`Inf`, and have all values $> -1.0$.
- Violations raise `ValueError` immediately.

#### Empirical Historical Regime Helper
`compute_historical_regime_stats(historical_df: pl.DataFrame, equity_weight: float = 0.60) -> tuple[float, float, float]` computes empirical annualized portfolio return, annualized volatility, and annualized inflation from `historical_df` so `historical_bootstrap` mode feeds real macroeconomic parameters to `classify_scenario` and the LLM payload.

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
```

#### Simulation Engine Algorithm (Real-Return Deflation)
All withdrawals and resulting portfolio balances are expressed in **today's real dollars** (purchasing-power adjusted). For each path $p \in [1, N]$ and month $t \in [1, M]$:
1. **Withdrawal Amount ($W_t$, in real dollars)**:
   $$W_t = \begin{cases}
   W_{\text{bridge}} & t \le D_{\text{bridge}} \\
   W_{\text{post}} & t > D_{\text{bridge}}
   \end{cases}$$
2. **Monthly Nominal Return ($R_{\text{nom}, t}$) & Monthly Inflation ($\pi_t$)**:
   - In `stochastic` mode:
     $$\sigma_{\text{monthly}} = \frac{\sigma_{\text{annual}}}{\sqrt{12}}, \quad \mu_{\text{monthly}} = \frac{\ln(1 + \mu_{\text{annual}}) - \frac{1}{2}\sigma_{\text{annual}}^2}{12}$$
     $$Z_t \sim \mathcal{N}(\mu_{\text{monthly}}, \sigma_{\text{monthly}}^2), \quad R_{\text{nom}, t} = e^{Z_t} - 1$$
     $$\pi_t = (1 + \pi_{\text{annual}})^{1/12} - 1$$
     *(Ensures the expected annual compound factor $E[\prod_{t=1}^{12}(1 + R_{\text{nom}, t})] = 1 + \mu_{\text{annual}}$.)*
   - In `historical_bootstrap` mode:
     Row index $k$ is sampled randomly with replacement from `historical_df`:
     $$y_{\text{monthly}, k} = (1 + y_{\text{10yr}, k})^{1/12} - 1$$
     $$R_{\text{nom}, t} = w_e \cdot r_{\text{sp500}, k} + (1 - w_e) \cdot y_{\text{monthly}, k}, \quad \pi_t = \text{cpi\_index}_k$$
3. **Real Monthly Return ($R_{\text{real}, t}$)**:
   $$R_{\text{real}, t} = \frac{1 + R_{\text{nom}, t}}{1 + \pi_t} - 1$$
4. **Monthly Balance ($S_t$, in real dollars)**:
   $$S_t = \max\bigl(0, (S_{t-1} - W_t) \times (1 + R_{\text{real}, t})\bigr)$$
   *Note: Withdrawals occur at the start of the month, and real growth applies to the remaining balance. NumPy return arrays must be passed directly into Polars without Python `.tolist()` boxing.*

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
4. **Chunk-Invariant Streaming XML Parser & Resource Safety**:
   - `parse_tokens` must loop over the buffer selecting the **earliest-occurring** tag (`<thought>`, `</thought>`, `<reflection>`, `</reflection>`, `<response>`, `</response>`) and drain all remaining tags at EOF so output is invariant to arbitrary chunk boundaries and raw tags never leak.
   - `stream_cot_sr` must wrap `requests.post(..., stream=True)` in a `with` context manager, handle mid-stream `requests.RequestException` gracefully by yielding a response error message, log malformed JSON lines via `loguru`, and stream Ollama's native `"thinking"` JSON field (used by reasoning models like `gemma4` / `inkling-2-mini`) directly into `"thought"` chunks alongside XML-parsed `"response"` tokens.
   - `generate_analysis_stream` accepts optional `chat_history: list[dict[str, str]] | None = None` so conversational follow-ups include prior RAM-only chat turns (including any saved baseline analysis).

---

## 4. UI Layer Specification (Streamlit)

- **Controls**: Starting balance slider, bridge duration slider, bridge withdrawal slider, post-bridge withdrawal slider, simulation mode selector, annual return / volatility / inflation sliders (stochastic), equity weight slider (historical bootstrap, default 60%), simulation duration slider, number of paths, seed, and cached Ollama model selector.
- **Caching & Paths**:
  - Wrap simulator calls with `@st.cache_data` keyed on `SimulationConfig`.
  - Cache `get_ollama_models()` with `@st.cache_data(ttl=30)` to prevent blocking HTTP calls on every slider drag.
  - Resolve `data/historical_regimes.csv` relative to the repository/package path rather than the process CWD.
- **Privacy & Rendering**:
  - Strictly zero external network calls (no remote CSS font `@import`s).
  - Use Polars (not Pandas) for chart path unpivoting and `width="stretch"` on `st.altair_chart`.
  - Include all active macro parameters (`mean_return_annual`, `volatility_annual`, `inflation_annual`, `equity_weight`) in `stats_payload`.
- **UI State & Chat**:
  - Render **Simulation Paths**, **AI Scenario Analyst**, and the **Chat Frame** vertically on the main view (with `st.chat_input` at top level, never hidden inside `st.tabs`) so the chat input stays pinned and immediately accessible while inspecting the chart.
  - Persist the latest baseline narrative in `st.session_state` so it remains visible across chat reruns.
  - Store conversation memory strictly in Streamlit's `st.session_state` (RAM-only) AND pass prior turns into `generate_analysis_stream`.
  - Render decomposed `sub_question` blocks cleanly with dedicated containers and preserve them in session history.

---

## 5. Development Phases

The project is built in five discrete, incremental phases adhering strictly to SDD/TDD and the Ping-Pong protocol:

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

---

## 6. Verification and Test Plan

- **Math Engine Tests**: Validate 100% success at `$0` withdrawals, 0% success on month-1 depletion, statistical lognormal mean accuracy, inflation/CPI sensitivity, configurable `equity_weight`, fail-fast validation, and `< 2s` runtime SLA for 10,000 × 360 paths.
- **Regime Tests**: Ensure the classifier returns the correct string for border values and rejects `NaN`/`Inf`/negative volatility.
- **Orchestrator & Mock Tests**: Verify offline socket/DNS blocking, chunk-invariant `parse_tokens` (including Hypothesis property tests), HTTP response closing (`with`), mid-stream error recovery, list decomposition, and multi-turn `chat_history` forwarding.
- **UI & Script Tests**: Headless `AppTest` coverage for `dashboard.py` (both modes, CWD safety, zero external URLs) and unit tests for `download_historical_data.py`.
- **Static & Security Gates**: `pytest --cov`, `ruff check`, `mypy --strict`, `bandit`, `deptry`, and `pip-audit` against frozen `uv.lock`.
