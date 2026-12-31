# MEST User Manual: Macro-Economic Scenario Tester

Welcome to the **Macro-Economic Scenario Tester (MEST)** user manual. MEST is a high-performance, privacy-first, local-first decumulation stress-testing analytics application. It allows you to model custom retirement spending plans—layering income streams, lumpy events, expense-ratio fee drag, and dynamic spending guardrails—and stress-test them against stochastic Monte Carlo distributions or 155+ years of historical U.S. economic data (`1871–2026`).

---

## 1. Prerequisites & Installation

Before running the application, ensure you have the following installed on your machine:
* **Python 3.12+**
* **`uv` Package Manager:** Used to manage virtual environments and dependencies.
* **Ollama (Optional but Recommended):** To use the **AI Scenario Analyst**, ensure you have a local Ollama server running with at least one model pulled (e.g., `llama3` or `gemma4:e4b`). You can download Ollama from [ollama.com](https://ollama.com). The application will dynamically detect and allow you to select any of your pulled models.

### Setup and Dependency Installation
1. Open your terminal and navigate to the project directory:
   ```bash
   cd /path/to/myFinances/mest
   ```
2. Install the package and dependencies inside a virtual environment using `uv`:
   ```bash
   uv sync
   ```
   This will automatically create a `.venv` directory and install `polars`, `numpy`, `nicegui`, `plotly`, `httpx`, `requests`, `loguru`, and the development/testing tools.

---

## 2. Running the Application

To start the local NiceGUI web server (`127.0.0.1:8501`):
```bash
uv run mest
```
Then open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your web browser.

---

## 3. Using the Dashboard Sliders

The left drawer (collapsible via the top-left menu button) contains all parameters to configure your portfolio planning and simulation settings. Hovering over any slider label displays a tooltip describing the parameter.

### Portfolio & Spending
* **Starting Principal:** The total size of your investment portfolio at the moment retirement starts (e.g. $1,000,000). All balances and withdrawals are modeled in **today's real purchasing-power dollars**.
* **Simulation Duration (Months):** The total length of the retirement test. Ranges from 5 years (60 months) to 30 years (360 months).
* **Base Monthly Spending ($):** Your baseline real monthly retirement spending in today's purchasing power before layering income streams (Social Security, pensions) or lumpy events in the **Cash Flows & Guardrails** panel.

### Macroeconomic Assumptions
* **Simulation Mode:**
  * **Monte Carlo Stochastic:** Generates random future returns from an unbiased arithmetic-mean lognormal distribution, deflated monthly by expected inflation into real returns.
  * **Historical Bootstrap (Block):** Resamples contiguous multi-month blocks (default `12` months) with replacement from paired U.S. stock (S&P 500 total return), constant-maturity 10-Year Treasury total returns (coupon income + duration/convexity price moves), and CPI inflation covering **1871–2026**, preserving real crash streaks, rate shocks (such as 1981 and 2022), and inflation waves.
  * **Historical Rolling Cohorts:** Deterministically backtests every actual historical retirement start date since **1871** through **2026** for your chosen horizon, displaying the exact **Worst** and **Best** cohort start dates.
* **Expected Annual Portfolio Return (%):** *(Stochastic only)* The expected arithmetic nominal annual return of your portfolio.
* **Expected Annual Portfolio Volatility (%):** *(Stochastic only)* The annual fluctuation (risk) of returns. Higher volatility represents greater **Sequence of Returns Risk (SORR)**—the risk that market drops occur early in retirement, permanently depleting your principal.
* **Expected Annual Inflation (%):** *(Stochastic only)* The annual inflation rate used to deflate nominal returns into real purchasing power.
* **Equity Allocation (% S&P 500):** *(Historical modes)* Percentage allocated to S&P 500 equities (default **60%**, with the remaining **40%** allocated to constant-maturity 10-Year U.S. Treasury total returns). Empirical annualized return, volatility, and inflation for the chosen mix are passed automatically to the regime classifier and AI Scenario Analyst.
* **Bootstrap Block Size (Months):** *(Historical Bootstrap only)* Length of contiguous historical blocks (`1–60` months, default `12`). Setting `1` samples independent single months.
* **Annual Portfolio Fee / ER (%):** *(All modes)* Annual expense ratio or advisory fee drag (`0.00%–2.50%`, e.g., `0.05%` index ETF or `1.00%` advisor AUM), compounded monthly across simulations, crisis overlays, and the safe spending solver.

### Advanced Settings
* **Number of Paths:** The number of simulated lifetimes in Stochastic and Historical Bootstrap modes (default `10,000`). Historical Rolling Cohorts automatically evaluates every historical start date instead.
* **Random Seed:** A fixed number used to generate random returns in Stochastic and Historical Bootstrap modes. Keeping this constant ensures deterministic comparisons.
* **AI Analyst Model:** Selects any locally installed chat-capable Ollama model (embedding-only models are automatically excluded).

---

## 4. Analyzing the Outputs

As soon as you adjust any drawer parameter, the high-performance Polars engine updates the results in under **0.2 seconds** without reloading the page.

### Stress Test Overview
At the top of the canvas, five metric cards summarize your portfolio's performance:
1. **Success Probability:** The percentage of simulated paths where your portfolio balance remained above $0 at the end of the simulation, accompanied by a status badge (**Strong** $\ge 90\%$, **Moderate** $80\text{–}89\%$, **At Risk** $< 80\%$).
2. **Median End Balance:** The mid-point outcome (50th percentile). Half of the simulations ended with more than this amount, and half ended with less.
3. **Worst 10% Balance:** The 10th percentile outcome. Represents a severe economic downturn (e.g. a 2008-style crisis).
4. **Best 10% Balance:** The 90th percentile outcome. Represents a highly favorable market boom.
5. **Avg Failure Month:** The average month at which depleted portfolios hit $0 (calculated only for paths that failed; displays `None` when 100% of paths survive). Helps identify how early your money might run out.

*(In **Historical Rolling Cohorts** mode, a banner directly below the metric cards also displays the total number of historical start dates evaluated along with the exact **Worst** and **Best** cohort start dates.)*

### Workspace Tabs (Below the KPI Strip)
The main canvas is organized into four clean tabs beneath the live KPI cards:
1. **Overview & Trajectory:** Portfolio Trajectory chart (default **Percentile Fan Chart** or **100 Sample Paths** toggle), clickable **Historical Crisis Overlays** (**1929 Depression**, **1966 Stagflation**, **1973 Oil Shock**, **2000 Dot-Com**, **2008 Financial Crisis**), **Safe Monthly Spending Solver**, and **Side-by-Side Scenario Comparison** (up to 3 RAM-pinned plans).
2. **Cash Flows & Guardrails:** **Income Streams & Lumpy Events** (recurring COLA or fixed nominal streams and one-time lump sums) and **Dynamic Spending Guardrails** (drawdown-triggered discretionary spending cuts with live **Avg Spending Cut %** and trigger-rate readouts).
3. **Stress Lab & Ledger:**
   * **Sensitivity Tornado:** Click **Run Sensitivity Scan** to perturb Spending, Principal, Fees, Horizon, and Macro/Equity assumptions (±1 step with shared random seed) and rank your single largest risk driver.
   * **Year-by-Year Cash-Flow Ledger:** Inspect annual beginning/ending balances (`P50` median, `P10` worst 10%, `P90` best 10%) alongside planned base spending and scheduled cash flows, and click **Export CSV** to download `mest-annual-ledger.csv` locally.
4. **AI Co-Pilot:** Baseline narrative analysis and multi-turn RAM conversation (typing in the persistent bottom chat bar from any tab automatically switches to **AI Co-Pilot**).

* **Save / Load Plan (`.json`):** Use **Save Plan** and **Load Plan** in the top navigation bar to download or restore a local `.json` snapshot of your full configuration (sliders, fee rate, cash flows, guardrails, and selected crises) without writing anything to a server or cloud database.

---

## 5. Using the AI Co-Pilot

Open the **AI Co-Pilot** tab (or type directly into the frosted-glass chat bar pinned at the bottom of the screen from any tab).

> [!NOTE]
> Choose your model via **AI Analyst Model** under **Advanced Settings** in the left drawer. Embedding-only models (such as `bge-m3` or `qwen3-embedding`) are filtered out automatically. Tool-capable models can invoke three deterministic local Polars tools directly inside chat: `simulate_what_if` (parameter overrides), `solve_safe_monthly_withdrawal` (exact safe spend for a target survival rate), and `run_sensitivity_scan` (ranked Tornado risk drivers).

### Running the Baseline Analysis
1. Click the **"Run AI Scenario Analysis"** button in the top-right corner of the AI Scenario Analyst card.
2. The application queries your local Ollama server asynchronously via `httpx` (keeping the UI responsive) and streams the model's output live:
   * **Chain of Thought (CoT):** Displays step-by-step financial reasoning (including Ollama's native `"thinking"` stream for reasoning models like `gemma4`) under the **Chain of Thought (CoT)** accordion.
   * **Self-Reflection (SR):** Displays the self-reflection steps under the **Self-Reflection (SR)** accordion, where the model checks its calculations for errors or fallacies.
   * **Narrative:** The final plain-English translation of your scenario settings and statistical realities streams directly inside the card and remains visible while you chat.

### Chatting with the LLM Analyst
Use the **"Ask a question about this scenario..."** input box pinned in the bottom bar to converse inside the **Conversation** feed:
* Ask follow-up questions like: *"Why does this portfolio fail?"* or *"How would a 1% advisory fee or delaying Social Security by 2 years affect my worst-case scenario?"*
* Follow-up questions automatically include both the saved baseline analysis and prior conversation turns so you can iterate naturally.
* **Privacy Check:** All chat histories and pinned scenarios are stored strictly in per-client Python RAM inside NiceGUI (`AppState`) and are never written to disk or sent to external cloud servers.
