# MEST Project Memory & Development Log

## Project Summary
The **Macro-Economic Scenario Tester (MEST)** is a reactive, local-first financial analytics dashboard for decumulation stress-testing.

## Environment & Configuration
- **OS:** macOS
- **Language:** Python
- **Package Manager:** `uv`
- **Testing Framework:** `pytest`
- **Architecture:** Polars (Data Engine) + NiceGUI & Plotly (UI) + Async `httpx` Ollama (Local LLM Reasoning via CoT/Self-Reflection & Tool Calling)

## Development Phases

### Phase 1: Project Initialization & Requirements Analysis
- **Decisions & Justifications:**
  - **Spec-Driven & Test-Driven Development (SDD/TDD):** Adopted CLI-based TDD and SDD workflows to guarantee code robustness and keep the codebase decoupled (Polars separate from Streamlit).
  - **Verification & Testing Isolation:** Prohibited live network/API calls in test runs; Ollama local LLM integrations must be mocked to ensure quick and deterministic test runs.
  - **Memory Log Restructuring:** Reorganized [MEMORY.md](MEMORY.md) into development phases to remain concise and readable for both LLMs and humans, storing only critical context for reconstruction.
  - **Simulation Engine Math Spec:** Selected start-of-month withdrawals as a conservative decumulation model, and defined two simulation modes: stochastic (lognormal) and historical bootstrap (sampling).
  - **Local CSV for Privacy:** Decided to store historical S&P 500, CPI, and Treasury returns in a local CSV file to eliminate external network calls.
  - **Cognitive Loop Specification:** Standardized the Ollama reasoning engine to use a Decomposed query parse step for inputs > 50 tokens, followed by Chain of Thought and Self-Reflection stages.
  - **Caching Mechanism**: Structured Streamlit's cache around a hashed `SimulationConfig` to meet the < 2 seconds latency constraint.
  - **Spec & Task Drafting:** Completed drafting [SPEC.md](SPEC.md) and [TODO.md](TODO.md), locking in system contracts and a 4-phase execution checklist to begin test-driven development.
  - **Git Branching Strategy:** Adopted a feature-branch workflow where each task in [TODO.md](TODO.md) is executed on a dedicated task branch, then committed and merged back to `master` to preserve a clean history.

### Phase 2: Orchestration Layer & LLM Integration (TDD)
- **Decisions & Justifications:**
  - **Custom XML structural tags:** Adopted explicit `<thought>`, `<reflection>`, and `<response>` tags inside Ollama system instructions. This ensures we can easily parse the single LLM response stream into logical blocks.
  - **Word-Count-Based Decomposition threshold:** Used a simple 50-word split threshold to determine when to trigger the query decomposition step to keep short queries fast and low-latency.
  - **Failure-Safe connection catch blocks:** Implemented try-except wrappers around `requests.post` calls to gracefully capture socket connections failures and yield an error indicator, rather than crashing the UI stream.

### Phase 3: Streamlit Interface & Visualizations
- **Decisions & Justifications:**
  - **Safe-buffer streaming parser:** Created a 15-character trailing string buffer inside the token parser to ensure XML tags split across multiple chunks are never cut in half when flushing text to the Streamlit containers.
  - **Dynamic Altair Long-Melting:** Melted the transposed 100 paths into a long-form DataFrame with a pre-mapped `status` column, enabling high-performance GPU-accelerated rendering of multi-color paths in the Altair line chart.
  - **RAM-Only Session State Memory:** Restricted conversation memory storage strictly to `st.session_state` to safeguard user privacy and ensure chat contents are lost upon tab closure/page reload.

### Phase 4: Integration, Verification & Optimization
- **Decisions & Justifications:**
  - **Offline Socket connecting blocks:** Added an `autouse=True` fixture patching python's `socket.socket` constructor to raise a `RuntimeError` on connection attempts. This proves that the test suite runs fully offline and all API calls are fully mocked.
  - **Port 8501 Dashboard check:** Started the Streamlit dashboard on port 8501 via `uv run` in the background and parsed stdout/stderr logs to verify error-free startup, stopping the process after verification.

### Phase 5: Audit Remediation & Hardening
- **Decisions & Justifications:**
  - **Real-Return Deflation for Inflation & CPI:** Selected real-return deflation ($R_{\text{real}, t} = (1 + R_{\text{nom}, t}) / (1 + \pi_t) - 1$) across both stochastic (`inflation_annual`) and historical bootstrap (`cpi_index`) modes so withdrawals and ending balances are consistently expressed in today's purchasing-power dollars.
  - **Unbiased Arithmetic Lognormal Drift:** Corrected monthly log-mean from $(\mu - \frac{1}{2}\sigma^2)/12$ to $(\ln(1 + \mu) - \frac{1}{2}\sigma^2)/12$ so expected annual compound return matches the arithmetic nominal mean input.
  - **Configurable Historical Bootstrap Allocation:** Exposed `equity_weight` (default `0.60`, range `0.0–1.0`) in `SimulationConfig` and the UI, and derived empirical historical return/volatility/inflation stats for accurate regime classification and LLM context.
  - **Zero-Copy NumPy-to-Polars Ingestion:** Replaced `returns.tolist()` boxing with in-place NumPy ufuncs and contiguous `(m, n)` month slices, cutting 10k×360 peak Python heap by >5× (`203.5 MB` → `< 40 MB`).
  - **Chunk-Invariant Streaming & Native Thinking Support:** Replaced the single-pass `if/elif` tag parser with `_XmlStreamParser` (earliest-tag loop + EOF drain) and streamed Ollama's native `"thinking"` JSON field directly into `"thought"` chunks for reasoning models (e.g., `gemma4`), wrapped in context-managed `with requests.post(..., stream=True)` with mid-stream recovery and `loguru` logging.
  - **Unified Polars UI & Working Chat Context:** Removed external Google Fonts (privacy), anchored `historical_regimes.csv` relative to the package, replaced Pandas `.melt()` with Polars `.unpivot()`, cached `get_ollama_models(ttl=30)`, moved AI Scenario Analyst + top-level pinned `st.chat_input` out of `st.tabs` onto the main view, and forwarded both `baseline_analysis` and prior RAM-only chat turns into `generate_analysis_stream`.
  - **Offline Socket/DNS Guard & Quality Gates:** Extended `conftest.py` to block IPv4/IPv6 sockets and DNS (`getaddrinfo`) while allowing in-process `AF_UNIX` `socketpair` IPC for Streamlit 1.69 `AppTest`; added `tests/test_ui.py` and `tests/test_scripts.py` (reaching 96% total branch coverage), configured `ruff` and `mypy --strict` in `pyproject.toml`, and upgraded `uv.lock`.
  - **Strict TDD & Atomic Commits:** Executed Phase 5 on `phase-5-bugfixes` with one atomic RED→GREEN→Refactor commit per bug fix and merged cleanly into `master` (`--no-ff`), keeping `AUDIT_REPORT.md` untracked.

### Phase 6: Pro Analytics Workbench & Quantitative AI Co-Pilot
- **Decisions & Justifications:**
  - **Circular Block Bootstrap & Rolling Historical Cohorts:** Added `bootstrap_block_size_months` (default `12`) to preserve multi-month market/inflation clustering, and `"historical_rolling"` mode to evaluate every real contiguous historical start cohort since 1871 with worst/best start-date attribution.
  - **Polars Percentile Trajectories:** Computed `p10/p25/p50/p75/p90` monthly trajectories across all simulated paths directly in Polars to power a clean shaded fan chart alongside the 100-path spaghetti view.
  - **Dedicated Safe-Withdrawal Solver (`core/solver.py`):** Separated binary-search bridge-withdrawal solving into its own module (SRP) for deterministic, sub-second safe-spend discovery.
  - **Structured `/api/chat` + Local `simulate_what_if` Tool Calling:** Upgraded the Ollama orchestrator to `/api/chat` with a whitelisted local Polars What-If tool (and automatic fallback when a model doesn't support tool calling), plus `filter_chat_models()` to hide embedding-only models from the UI dropdown.

### Phase 7: NiceGUI + Plotly + Async `httpx` Migration
- **Decisions & Justifications:**
  - **Clean Replacement of Streamlit/Altair with NiceGUI/Plotly:** Chose NiceGUI for true event-driven WebSocket reactivity (eliminating full-script reruns), native FastAPI/asyncio non-blocking LLM streaming, and future Boldin-grade multipage scalability; chose Plotly (`plotly.graph_objects`) for Python-native interactive charts.
  - **Native Async `httpx` Streaming:** Added `httpx.AsyncClient` streaming (`astream_analysis`, `afetch_ollama_models`) alongside the existing synchronous API so Ollama streams token-by-token without blocking NiceGUI's event loop.
  - **SRP UI Modularization:** Decomposed the monolithic `dashboard.py` into `ui/app.py`, `ui/state.py`, `ui/charts.py`, and `ui/components/{sidebar,metrics,workbench,analyst}.py`, keeping per-client state strictly in RAM and zero external CDN/font dependencies.
  - **Airy Light-Theme Redesign & Zero-CVE Cutover:** Styled the NiceGUI shell and Plotly charts with an airy light editorial aesthetic (alabaster `#F7F9FC` canvas, elevated white cards, status-badged KPIs, monochrome Material icons, top nav bar, and frosted bottom chat footer). Removing `streamlit` and `altair` eliminated 12 transitive packages and brought production `pip-audit` vulnerabilities to 0.

### Phase 8: Cash-Flow Timeline, Dynamic Guardrails, Crisis Overlays & Local Plan JSON
- **Decisions & Justifications:**
  - **Multi-Stream COLA & Nominal Cash Flows (`core/cashflows.py`):** Added immutable `CashFlowEvent` tuples to `SimulationConfig` so Social Security, pensions, mortgages, and lump-sum events compile into vectorized monthly net withdrawals without breaking `lru_cache` hashing.
  - **Guyton–Klinger Drawdown Guardrails:** Implemented optional real-balance drawdown spending trims on discretionary base withdrawals (leaving fixed/contractual `CashFlowEvent` items untouched) and surfaced `average_spending_cut_pct` and `pct_paths_guardrail_triggered`.
  - **Named Historical Crisis Overlays (`core/crises.py`):** Added 5 iconic historical crisis cohorts (1929 Great Depression, 1966 Stagflation, 1973 Oil Shock, 2000 Dot-Com, 2008 GFC) replayed with the user's exact cash flows and guardrails and plotted directly on the Plotly fan chart.
  - **Opt-In Local JSON Persistence:** Added schema-versioned `to_plan_dict()` / `from_plan_dict()` browser download/upload so users can save/restore complex plans locally while keeping live app state strictly in RAM.
  - **Unified Base Spending Model (Bridge Removal):** Removed the redundant 2-phase bridge parameters (`bridge_duration_months`, `bridge_monthly_withdrawal`, `post_bridge_monthly_withdrawal`) in favor of a single `Base Monthly Spending` (`monthly_withdrawal`) combined with structured `CashFlowEvent` streams (Social Security, pensions, mortgages, lump sums) and upgraded the solver to `solve_safe_monthly_withdrawal`.

### Phase 9: Bond Total-Return Math, Expense-Ratio Fee Drag & Refreshed 2024–2026 Data
- **Decisions & Justifications:**
  - **Constant-Maturity 10-Yr Treasury Total Return (`compute_treasury_10yr_total_returns`):** Replaced yield-only bond approximation with exact semiannual par-bond total return (monthly coupon + exact duration/convexity price change over remaining maturity $10 - 1/12$ years), capturing real rate-shock drawdowns (1969, 1981, 2022) while keeping the 4-column CSV schema 100% backward compatible.
  - **Monthly Compounded Expense-Ratio Fee Drag (`annual_fee_rate`):** Applied `(1 - f)^(1/12)` uniformly across stochastic, historical bootstrap, rolling cohorts, crisis overlays, solver, and What-If tool calls so DIY ETF vs. high-fee advisor drag compounds accurately over 30 years.
  - **Dynamic `shillerdata.com` HTTPS Discovery:** Updated `scripts/download_historical_data.py` to discover Robert Shiller's latest `ie_data.xls` HTTPS link from `https://shillerdata.com/` (since Yale retired HTTPS on `www.econ.yale.edu/~shiller`), refreshing `data/historical_regimes.csv` through September 2026 (1,868 monthly records).

### Phase 10: Diagnostics Suite, Multi-Tab Workspace & Upgraded AI Analyst Tools
- **Decisions & Justifications:**
  - **Variance-Reduced Sensitivity Tornado (`core/diagnostics.py`):** Perturbs each parameter ±1 step holding the exact same `seed` (common random numbers) with a capped `scan_paths=2000` budget in stochastic/bootstrap modes so the full 12-run Tornado sweep finishes in <0.3s while ranking levers accurately.
  - **Zero-Cost Year-by-Year Cash-Flow Ledger:** Derived annual P50/P10/P90 balance progression and planned cash-flow reconciliation directly from `monthly_percentiles` + `build_cashflow_vectors` with RFC-4180 `.csv` download — zero extra simulation latency.
  - **3-Tool Quantitative AI Analyst:** Extended Ollama `/api/chat` with `solve_safe_monthly_withdrawal` and `run_sensitivity_scan` alongside `simulate_what_if` so natural-language optimization and risk-driver questions return verified Polars numbers.
  - **4-Tab Airy Workspace & Unified Reasoning Modal:** Reorganized the main canvas into pronounced segmented pill tabs (**Overview & Trajectory**, **Cash Flows & Guardrails**, **Stress Lab & Ledger**, and **AI Analyst**) below the persistent 5-KPI strip, with auto-navigation to **AI Analyst** when submitting from the pinned bottom chat bar, and consolidated inline CoT/SR accordions into a discreet **Reasoning** pop-up dialog.
  - **Synced Slider + Fine Type-In Controls (`labeled_slider`):** Paired every slider across the sidebar drawer, guardrails, and safe-spending solver with a bidirectionally synced `ui.number` input for exact dollar/month/basis-point entry alongside comma-formatted pill readouts.
