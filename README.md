# MEST: Macro-Economic Scenario Tester

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![NiceGUI](https://img.shields.io/badge/frontend-NiceGUI-5898d4.svg)](https://nicegui.io/)
[![Plotly](https://img.shields.io/badge/charts-Plotly-3F4F75.svg)](https://plotly.com/python/)
[![Polars](https://img.shields.io/badge/engine-Polars-orange.svg)](https://pola.rs/)
[![Local LLM](https://img.shields.io/badge/LLM-Ollama-000000.svg)](https://ollama.com/)

MEST (Macro-Economic Scenario Tester) is a high-performance, privacy-first, local-first decumulation stress-testing analytics application. It allows you to model custom retirement spending plans—layering income streams (Social Security, pensions), lumpy events, expense-ratio fee drag, and bear-market spending guardrails—and stress-test them against stochastic Monte Carlo distributions or 155+ years of historical U.S. economic data (`1871–2026`).

Additionally, MEST integrates with local Ollama instances to run an **AI Scenario Analyst** which utilizes a structured cognitive reasoning architecture (Chain of Thought & Self-Reflection) to generate plain-English risk assessments.

---

## 🌟 Key Features

1. **High-Performance Math Engine:** Vectorized Monte Carlo and historical bootstrap simulations powered by [Polars](https://pola.rs/) executing 10,000 × 360-month paths in under **0.2 seconds** (well below the 2-second SLA).
2. **Three Real-Dollar Simulation Modes:**
   - **Monte Carlo Stochastic:** Generates paths using unbiased arithmetic-mean lognormal return distributions deflated by expected annual inflation into today's real dollars.
   - **Historical Bootstrap (Block):** Resamples contiguous multi-month blocks (configurable 1-60 months, default 12) of paired S&P 500 total returns, constant-maturity 10-Year Treasury total returns (coupon + exact duration/convexity price changes, default 60/40 mix), and CPI inflation covering **1871–2026**, with configurable annual portfolio fee / expense-ratio drag.
   - **Historical Rolling Cohorts:** Deterministically backtests every actual historical retirement start date since 1871 (through September 2026) and reports your worst and best historical cohort start dates.
3. **Cash Flows, Guardrails & Crisis Overlays:**
   - **Multi-Stream Cash Flows & Lumpy Events:** Layer COLA-adjusted (real) or fixed nominal income streams (Social Security, pensions) and expenses/lump sums (mortgages, tuition, downsizing) onto your base decumulation plan.
   - **Dynamic Spending Guardrails:** Optional Guyton–Klinger bear-market drawdown spending cuts on discretionary withdrawals with live `Avg Spending Cut %` and trigger-rate metrics.
   - **Named Historical Crisis Overlays:** One-click overlay of **1929 Depression**, **1966 Stagflation**, **1973 Oil Shock**, **2000 Dot-Com**, and **2008 Financial Crisis** replayed against your exact plan directly on the Percentile Fan Chart.
   - **Opt-In Local Plan JSON:** Export or import complete plans (`.json`) via the header bar while keeping active session state strictly in RAM.
4. **Stress Lab, Ledger & Decision Workbench:**
   - **Multi-Tab Workspace:** Clean 4-tab navigation (**Overview & Trajectory**, **Cash Flows & Guardrails**, **Stress Lab & Ledger**, **AI Analyst**) below a persistent live 5-KPI summary strip.
   - **Sensitivity Tornado Chart:** One-click shared-seed ±1-step Polars sweep ranking which assumption (Spending, Principal, Fees, Horizon, Return/Inflation/Volatility, or Equity Allocation) moves survival odds the most.
   - **Year-by-Year Cash-Flow Ledger:** Auditable annual table (Start/End P50, P10, P90 balances, planned base spending, scheduled incomes/expenses, net withdrawals) with one-click local `.csv` export.
   - **Safe Monthly Spending Solver & Side-by-Side Scenario Comparison:** Binary search over Polars (honoring active cash flows, fees, and guardrails) plus up to 3 RAM-pinned plans with exact deltas.
5. **Quantitative AI Analyst:**
   - Uses local LLMs (like `gemma4:e4b` or `llama3`) via native async `httpx` streaming against Ollama `/api/chat` (automatically filtering out embedding-only models), supporting both XML-tagged output and Ollama's native `"thinking"` stream.
   - Supports **three verified local Polars tools** (`simulate_what_if`, `solve_safe_monthly_withdrawal`, and `run_sensitivity_scan`, with automatic fallback for non-tool models) so What-If, safe-spend, and risk-driver questions return exact Polars numbers directly inside the chat.
   - Implements **Decomposed Query Parsing** $\rightarrow$ **Chain of Thought (CoT)** $\rightarrow$ **Self-Reflection (SR)** (accessible via a discreet **Reasoning** pop-up modal) with baseline-aware multi-turn RAM chat and a persistent bottom chat bar that auto-switches to **AI Analyst**.
6. **Interactive Data Visualization:** Pure-Python **Plotly** (`ui.plotly`) **Percentile Fan Charts** (`P10-P90` / `P25-P75` / Median) with historical crisis overlays, **Sensitivity Tornado Charts**, and batched **100 Sample Paths** charts powered purely by Polars with smooth zoom, pan, and hover tooltips — zero external font/CDN requests.

---

## 🏗️ System Architecture

MEST is designed with a decoupled, three-tier, local-first analytical layout:

```mermaid
graph TD
    UI[NiceGUI + Plotly Reactive Frontend] -->|User Settings & Params| Core[Polars Data Engine & Solver]
    Core -->|Simulation Matrices & Percentiles| Stats[Statistical Summary JSON]
    Stats -->|JSON Payload| Orchestrator[Async httpx Ollama /api/chat Orchestration]
    Orchestrator -->|simulate_what_if Tool Calls| Core
    UI -->|Interactive Prompt & Per-Client RAM State| Orchestrator
    Orchestrator -->|Non-Blocking CoT + SR + What-If + Answer| UI
```

### Module File References
* **Frontend UI Shell:** [app.py](src/mest/ui/app.py), [state.py](src/mest/ui/state.py), [charts.py](src/mest/ui/charts.py), and [components/](src/mest/ui/components/) (`sidebar.py`, `metrics.py`, `planning.py`, `diagnostics.py`, `workbench.py`, `analyst.py`) manage the 4-tab workstation, Plotly charts (fan, sample paths, Tornado), cash flows & guardrails, annual ledger CSV export, solver, scenario comparison, opt-in JSON plan export/import, and live async chat.
* **Math Engine:** [simulator.py](src/mest/core/simulator.py), [cashflows.py](src/mest/core/cashflows.py), [crises.py](src/mest/core/crises.py), and [diagnostics.py](src/mest/core/diagnostics.py) handle Monte Carlo, circular block bootstrap, rolling cohorts, COLA/nominal cash flows, spending guardrails, named crisis replays, Tornado sensitivity scans, annual cash-flow ledgers, and Polars percentiles.
* **Withdrawal Solver:** [solver.py](src/mest/core/solver.py) runs binary-search safe monthly spending solving.
* **AI Orchestrator:** [orchestrator.py](src/mest/llm/orchestrator.py) manages native async `httpx` `/api/chat`, local Polars tool calling (`simulate_what_if`, `solve_safe_monthly_withdrawal`, `run_sensitivity_scan`), XML/thinking streaming, and model filtering.
* **Scenario Classifier:** [classifier.py](src/mest/llm/classifier.py) deterministically classifies economic regimes.

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.12+**
- **`uv` Package Manager:** [astral-sh/uv](https://github.com/astral-sh/uv)
- **Ollama (Optional):** Download from [ollama.com](https://ollama.com) and ensure the service is running. Pull a model of your choice, e.g.:
  ```bash
  ollama pull gemma4:e4b
  ```

### 2. Setup & Installation
Clone the repository and install all dependencies in a virtual environment via `uv`:
```bash
cd /path/to/myFinances/mest
uv sync
```

### 3. Launching the App
Start the local NiceGUI server (`127.0.0.1:8501`):
```bash
uv run mest
```
Then open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser.

---

## 🧪 Running Tests & Quality Checks

The project is backed by an offline test suite (101 tests blocking external IPv4/IPv6 sockets and DNS while permitting local loopback/ASGI test sockets) covering mathematical edge cases, constant-maturity 10-Year Treasury total returns, annual expense-ratio fee drag, COLA/nominal cash flows, dynamic spending guardrails, named historical crisis overlays, Sensitivity Tornado scans & annual ledgers, block bootstrap & rolling cohorts, safe withdrawal solving, regime classification, mocked sync & async `httpx` Ollama `/api/chat` & 3-tool Polars execution, pure-Python Plotly figures & JSON plan state, scripts, and headless NiceGUI `User` UI flows:
```bash
uv run pytest --cov=src/mest --cov-branch
uv run ruff check src tests scripts
uv run mypy src tests scripts
```

---

## 📖 Learn More
For detailed guides on how to configure decumulation parameters, navigate the UI widgets, or configure the AI Analyst model dropdown, check out the comprehensive [MEST User Manual](MANUAL.md).
