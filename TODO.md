# TODO: MEST Execution Tasks

This document lists the step-by-step implementation tasks mapped to the development phases in [SPEC.md]
---

## Phase 1: Data Engine & Simulation Core (TDD)
- [x] **Task 1.1**: Prepare local historical data file: `data/historical_regimes.csv` containing date, S&P 500 total return, CPI index, and 10-Yr Treasury yield.
- [x] **Task 1.2**: Write failing unit tests in `tests/test_core.py` for data ingestion and loader logic.
- [x] **Task 1.3**: Implement `mest/core/data_loader.py` to pass tests.
- [x] **Task 1.4**: Write failing unit tests in `tests/test_core.py` for the Monte Carlo simulation core (verifying path generation, success probability logic, and edge cases like zero withdrawals or total depletion).
- [x] **Task 1.5**: Implement vectorized Polars simulation core in `mest/core/simulator.py`.
- [x] **Task 1.6**: Audit test coverage on `core` engine to verify $\ge 95\%$ coverage and measure simulation runtime to ensure sub-2-second performance.

## Phase 2: Orchestration Layer & LLM Integration (TDD)
- [x] **Task 2.1**: Write failing unit tests in `tests/test_llm.py` for the deterministic scenario classifier.
- [x] **Task 2.2**: Implement `mest/llm/classifier.py` scenario classification rules.
- [x] **Task 2.3**: Write failing unit tests in `tests/test_llm.py` for the Ollama integration, verifying the reasoning loop (Decomposed routing, CoT parsing, Self-Reflection parsing) using complete API mocks.
- [x] **Task 2.4**: Implement `mest/llm/orchestrator.py` logic.

## Phase 3: Streamlit Interface & Visualizations
- [x] **Task 3.1**: Create Streamlit layout in `mest/ui/dashboard.py` (including sidebar parameters and tooltips).
- [x] **Task 3.2**: Hook up the Polars simulation core to Streamlit with caching.
- [x] **Task 3.3**: Integrate the Ollama orchestration layer into the UI with asynchronous streaming of CoT, Self-Reflection, and final output.

## Phase 4: Integration, Verification & Optimization
- [x] **Task 4.1**: Execute integration tests and perform manual UI verification.
- [x] **Task 4.2**: Verify that Ollama calls are fully blocked/mocked in tests.
- [x] **Task 4.3**: Perform final documentation updates in [MEMORY.md].

## Phase 5: Audit Remediation & Hardening (SDD/TDD)
- [x] **Task 5.1**: Harden `data_loader.py` against nulls, NaN/Inf, bad/unsorted/duplicate dates, `<= -1.0` bounds, empty CSVs, Int64 columns, and preserve exception chaining (`B904`).
- [x] **Task 5.2**: Add fail-fast input validation to `SimulationConfig` and `run_simulation` (reject invalid bounds, negative values, NaN/Inf, empty/corrupt bootstrap frames).
- [x] **Task 5.3**: Fix stochastic lognormal monthly drift formula (`log1p(mu)`) so empirical annual mean matches `mean_return_annual`.
- [x] **Task 5.4**: Implement real-return inflation/CPI deflation (`inflation_annual` and `cpi_index`), configurable `equity_weight` (default 0.60), and `compute_historical_regime_stats()`.
- [x] **Task 5.5**: Remove `returns.tolist()` memory churn in `simulator.py`, fix `mypy --strict` return-type casts, and add `< 2s` performance SLA test.
- [x] **Task 5.6**: Validate finite/non-negative inputs in `classifier.py` and clean up `RET505`.
- [x] **Task 5.7**: Rewrite `parse_tokens` in `orchestrator.py` for earliest-tag looping and EOF tag draining with chunk-invariance tests.
- [x] **Task 5.8**: Fix `orchestrator.py` HTTP context manager (`with`), mid-stream error handling, `loguru` logging, `decompose_query` parser, and multi-turn `chat_history` forwarding.
- [x] **Task 5.9**: Remediate `dashboard.py` (privacy font removal, CWD-independent CSV path, cached `get_ollama_models`, Polars unpivot, `width="stretch"`, full macro payload + `equity_weight` slider, chat memory + sub-question rendering, strict typing) and add `tests/test_ui.py` (`AppTest`).
- [x] **Task 5.10**: Harden `scripts/download_historical_data.py` (`https://`, remove unused `E` & `os`, safe `float_to_date_str`, `loguru`) and add `tests/test_scripts.py`.
- [x] **Task 5.11**: Fix `tests/conftest.py` (DNS block + strict typing) and `test_llm.py`/`test_core.py`, clean up `pyproject.toml` deps/dev-group/tool configs, upgrade `uv.lock` (`pip-audit`), and fix dead links/docs in `README.md`, `MANUAL.md`, `MEMORY.md`.
- [x] **Task 5.12**: Move AI Scenario Analyst & top-level pinned `st.chat_input` out of `st.tabs` onto the main view directly below the chart (matching `PRD.md` §4.3) and persist baseline analysis in `st.session_state` across chat reruns.
- [x] **Task 5.13**: Support Ollama's native `"thinking"` stream field in `orchestrator.py`, forward saved `baseline_analysis` into follow-up chat `chat_history`, and show live waiting/thinking status + non-empty fallback in `dashboard.py`.

## Phase 6: Pro Analytics Workbench & Quantitative AI Co-Pilot (SDD/TDD)
- [x] **Task 6.1**: Implement circular Block Bootstrap (`bootstrap_block_size_months`), Rolling Historical Cohorts (`historical_rolling` with worst/best cohort dates), and Polars `monthly_percentiles` (`p10/p25/p50/p75/p90`) in `src/mest/core/simulator.py`.
- [x] **Task 6.2**: Implement binary-search Safe Bridge Withdrawal Solver (`solve_safe_bridge_withdrawal`, `SolverResult`) in `src/mest/core/solver.py`.
- [x] **Task 6.3**: Upgrade `src/mest/llm/orchestrator.py` to structured `/api/chat`, local `simulate_what_if` tool calling with non-tool fallback, and `filter_chat_models()`.
- [x] **Task 6.4**: Upgrade `src/mest/ui/dashboard.py` with Percentile Fan Chart + Sample Paths toggle, Rolling Historical Cohorts mode, Block Size slider, Safe Withdrawal Solver panel, Side-by-Side Scenario Comparison, filtered Ollama models, and verified Polars What-If chat cards + `tests/test_ui.py` coverage.
- [x] **Task 6.5**: Update `README.md`, `MANUAL.md`, `MEMORY.md` for Phase 6 and verify full test/lint/type/security suite on branch `phase-6-pro-analytics`.

## Phase 7: NiceGUI + Plotly + Async `httpx` Migration (SDD/TDD)
- [x] **Task 7.1**: Lock Phase 7 contracts in `SPEC.md`, `PRD.md`, `TODO.md`, `MEMORY.md` and add `nicegui`, `plotly`, `httpx`, and `pytest-asyncio` to `pyproject.toml`.
- [x] **Task 7.2**: Implement `src/mest/ui/state.py` (per-client RAM `AppState`, LRU simulation cache, TTL Ollama cache) and `src/mest/ui/charts.py` (pure-Python Plotly fan & sample-path figures) with TDD tests in `tests/test_ui_state_charts.py`.
- [x] **Task 7.3**: Add native async `httpx.AsyncClient` streaming (`astream_analysis`, `astream_cot_sr`, `adecompose_query`, `afetch_ollama_models`) to `src/mest/llm/orchestrator.py` with async TDD tests in `tests/test_llm.py`.
- [x] **Task 7.4**: Implement NiceGUI shell (`src/mest/ui/app.py`), `components/sidebar.py`, and `components/metrics.py` with headless NiceGUI `User` TDD tests.
- [x] **Task 7.5**: Implement `components/workbench.py` (Solver + Side-by-Side Scenario Comparison) and `components/analyst.py` (Baseline Narrative + async streaming CoT/SR/What-If chat + pinned footer input) with headless `User` TDD tests.
- [x] **Task 7.6**: Clean cutover — remove legacy `src/mest/ui/dashboard.py`, drop `streamlit` and `altair` from `pyproject.toml`, re-lock `uv.lock`, update `README.md`/`MANUAL.md`, and verify all test, coverage, lint, typing, and security gates on `phase-7-nicegui-migration`.

## Phase 8: Cash-Flow Timeline, Dynamic Guardrails, Crisis Overlays & Local Plan JSON (SDD/TDD)
- [x] **Task 8.1**: Lock Phase 8 contracts in `SPEC.md`, `PRD.md`, `TODO.md`, and `MEMORY.md` on branch `phase-8-cashflows-guardrails-crises`.
- [x] **Task 8.2**: Implement `CashFlowEvent` (`src/mest/core/cashflows.py`) and vectorized cash-flow + dynamic drawdown guardrail mechanics in `src/mest/core/simulator.py` with TDD unit & SLA tests.
- [x] **Task 8.3**: Implement named historical crisis catalog & replay engine (`src/mest/core/crises.py`) with TDD unit tests covering full & partial horizons, equity weights, cash flows, and guardrails.
- [x] **Task 8.4**: Add schema-versioned `.json` plan export/import + crisis state in `src/mest/ui/state.py` and crisis overlay traces in `src/mest/ui/charts.py` with TDD unit tests.
- [x] **Task 8.5**: Build NiceGUI Phase 8 UI (`components/planning.py`, crisis overlay toggles & summary badges on trajectory card, header Export/Import Plan actions, AI stats payload enrichment) with headless `User` tests.
- [x] **Task 8.6**: Update `README.md`, `MANUAL.md`, and `MEMORY.md` and run full verification (`pytest --cov`, `ruff`, `mypy --strict`, `bandit`, `deptry`).
- [x] **Task 8.7**: Remove redundant hardcoded bridge-period parameters (`bridge_duration_months`, `bridge_monthly_withdrawal`, `post_bridge_monthly_withdrawal`) in favor of unified `Base Monthly Spending` (`monthly_withdrawal`) + structured `CashFlowEvent` streams across core engine, solver (`solve_safe_monthly_withdrawal`), LLM tool schema, NiceGUI UI, tests, and docs.

## Phase 9: Bond Total-Return Math, Expense-Ratio Fee Drag & Refreshed 2024–2026 Data (SDD/TDD)
- [x] **Task 9.1**: Lock Phase 9 contracts in `SPEC.md`, `PRD.md`, `TODO.md`, and `MEMORY.md` on branch `phase-9-bond-tr-fees-data`.
- [x] **Task 9.2**: Implement exact constant-maturity 10-Year Treasury total-return math (`compute_treasury_10yr_total_returns`) and `annual_fee_rate` fee drag across `simulator.py`, `solver.py`, `crises.py`, and `orchestrator.py` with TDD tests.
- [x] **Task 9.3**: Upgrade `scripts/download_historical_data.py` to discover latest HTTPS `ie_data.xls` from `https://shillerdata.com/` with unit tests and refresh `data/historical_regimes.csv` through 2026.
- [x] **Task 9.4**: Wire `Annual Portfolio Fee / ER (%)` slider in `sidebar.py`, `.json` plan state & dynamic CSV date range in `state.py`/`sidebar.py`, and math explainer in `app.py` with TDD tests.
- [x] **Task 9.5**: Sync `README.md`, `MANUAL.md`, and `TODO.md` and run full verification (`pytest --cov`, `ruff`, `mypy --strict`, `bandit`, `deptry`).

## Phase 10: Diagnostics Suite, Multi-Tab Workspace & Upgraded AI Analyst Tools (SDD/TDD)
- [x] **Task 10.1**: Lock Phase 10 contracts in `SPEC.md`, `PRD.md`, `TODO.md`, and `MEMORY.md` on branch `phase-10-diagnostics-tabs-tools`.
- [x] **Task 10.2**: Implement Sensitivity Tornado scanner (`run_sensitivity_scan`) and Year-by-Year Cash-Flow Ledger (`build_annual_ledger`, `ledger_to_csv`) in `src/mest/core/diagnostics.py` with TDD tests in `tests/test_diagnostics.py`.
- [x] **Task 10.3**: Add `solve_safe_monthly_withdrawal` and `run_sensitivity_scan` deterministic Polars tool calling to `src/mest/llm/orchestrator.py` with sync & async TDD tests in `tests/test_llm.py`.
- [x] **Task 10.4**: Add Plotly Tornado chart (`build_sensitivity_tornado_figure`), Stress Lab & Ledger component (`src/mest/ui/components/diagnostics.py`), and 4-tab NiceGUI workspace navigation (`src/mest/ui/app.py`) with TDD unit & headless `User` tests.
- [x] **Task 10.5**: Sync `README.md`, `MANUAL.md`, and `TODO.md`, run full verification (`pytest --cov`, `ruff`, `mypy --strict`, `bandit`, `deptry`), and launch `uv run mest` from the branch for live testing.
- [x] **Task 10.6**: Rename `AI Co-Pilot` tab to `AI Analyst` and replace inline CoT/SR accordions with a discreet `Reasoning` pop-up modal uniting Chain of Thought and Self-Reflection.
- [x] **Task 10.7**: Style workspace tabs as pronounced segmented navigation pills and pair every slider across sidebar, guardrails, and solver with a synced fine-precision type-in box (`labeled_slider`).
