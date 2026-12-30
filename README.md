# MEST: Macro-Economic Scenario Tester

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Polars](https://img.shields.io/badge/engine-Polars-orange.svg)](https://pola.rs/)
[![Local LLM](https://img.shields.io/badge/LLM-Ollama-000000.svg)](https://ollama.com/)

MEST (Macro-Economic Scenario Tester) is a high-performance, privacy-first, local-first decumulation stress-testing analytics application. It allows you to model custom phased retirement withdrawals (such as early-retirement bridge periods) and stress-test them against stochastic Monte Carlo distributions or 150+ years of historical U.S. economic data.

Additionally, MEST integrates with local Ollama instances to run an **AI Scenario Analyst** which utilizes a structured cognitive reasoning architecture (Chain of Thought & Self-Reflection) to generate plain-English risk assessments.

---

## 🌟 Key Features

1. **High-Performance Math Engine:** Vectorized Monte Carlo and historical bootstrap simulations powered by [Polars](https://pola.rs/) executing 10,000 × 360-month paths in under **0.2 seconds** (well below the 2-second SLA).
2. **Dual Real-Dollar Simulation Modes:**
   - **Monte Carlo Stochastic:** Generates paths using unbiased arithmetic-mean lognormal return distributions deflated by expected annual inflation into today's real dollars.
   - **Historical Bootstrap:** Randomly samples paired monthly S&P 500 total returns, 10-Year Treasury yields (configurable equity/bond allocation, default 60/40), and CPI inflation dating back to **1871**, deflated into real purchasing-power dollars.
3. **Phased Retirement Modeling:** Flexible inputs for an early retirement **"Bridge Period"** (configured by month duration and a bridge withdrawal amount) followed by a **"Post-Bridge Period"** withdrawal amount.
4. **AI Scenario Analyst:**
   - Uses local LLMs (like `gemma4:e4b` or `llama3`) via Ollama, supporting both XML-tagged output and Ollama's native `"thinking"` stream for reasoning models.
   - Implements a cognitive reasoning loop: **Decomposed Query Parsing** (for long inputs) $\rightarrow$ **Chain of Thought (CoT)** reasoning $\rightarrow$ **Self-Reflection (SR)** verification.
   - Displays the baseline narrative and a RAM-only multi-turn chat box directly below the chart, forwarding the baseline analysis and prior turns into follow-up questions.
5. **Interactive Data Visualization:** Dynamic Altair charts for 100 sample portfolio paths showing successful outcomes (blue) vs failures/depletions (red) with zoom, pan, and hover support.

---

## 🏗️ System Architecture

MEST is designed with a decoupled, three-tier, local-first analytical layout:

```mermaid
graph TD
    UI[Streamlit Frontend App] -->|User Settings & Params| Core[Polars Data Engine]
    Core -->|Monte Carlo Simulation Matrices| Stats[Statistical Summary JSON]
    Stats -->|JSON Payload| Orchestrator[Ollama LLM Orchestration]
    UI -->|Interactive Prompt| Orchestrator
    Orchestrator -->|Asynchronous Streamed CoT + SR + Answer| UI
```

### Module File References
* **Frontend UI:** [dashboard.py](src/mest/ui/dashboard.py) manages the sliders, layouts, and sessions.
* **Math Engine:** [simulator.py](src/mest/core/simulator.py) handles Monte Carlo calculations and historical bootstrap distributions.
* **AI Orchestrator:** [orchestrator.py](src/mest/llm/orchestrator.py) manages prompts, parses XML tags, and streams LLM output.
* **Scenario Classifier:** [classifier.py](src/mest/llm/classifier.py) deterministically classifies economic regimes.

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.12+**
- **`uv` Package Manager:** [astral-sh/uv](https://github.com/astral-sh/uv)
- **Ollama (Optional):** Download from [ollama.com](https://ollama.com) and ensure the service is running. Pull a model of your choice, e.g.:
  ```bash
  ollama pull gemma4:e2b
  ```

### 2. Setup & Installation
Clone the repository and install all dependencies in a virtual environment via `uv`:
```bash
cd /path/to/myFinances/mest
uv sync
```

### 3. Launching the App
Start the local Streamlit server:
```bash
uv run streamlit run src/mest/ui/dashboard.py
```
This will automatically launch the dashboard in your default browser at `http://localhost:8501`.

---

## 🧪 Running Tests & Quality Checks

The project is backed by an offline test suite (blocking IPv4/IPv6 sockets and DNS) covering mathematical edge cases, regime classification, mocked Ollama streams, scripts, and headless Streamlit `AppTest` UI flows (96% branch coverage):
```bash
uv run pytest --cov=src/mest --cov-branch
uv run ruff check src tests scripts
uv run mypy src tests scripts
```

---

## 📖 Learn More
For detailed guides on how to configure decumulation parameters, navigate the UI widgets, or configure the AI Analyst model dropdown, check out the comprehensive [MEST User Manual](MANUAL.md).
