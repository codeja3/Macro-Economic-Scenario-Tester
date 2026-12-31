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

### Portfolio Trajectory, Crisis Overlays & Cash-Flow Planning
* **Chart View Toggle:** Switch between the default **Percentile Fan Chart** (`P10–P90` outer band, `P25–P75` inner band, solid blue `P50` median, dotted red `P10` downside) and **100 Sample Paths** (blue surviving paths vs. red depleted paths). Scroll to zoom, drag to pan, double-click to reset.
* **Historical Crisis Overlays:** Click any named crisis pill above the fan chart (**1929 Depression**, **1966 Stagflation**, **1973 Oil Shock**, **2000 Dot-Com**, **2008 Financial Crisis**) to replay your exact plan against that real historical regime and inspect survival/depletion outcome badges below the chart.
* **Income Streams & Lumpy Events:** Add recurring income streams (Social Security, pensions), recurring expenses (mortgages), or one-time lump sums (`Start Mo == End Mo`) in either **COLA** (inflation-adjusted real dollars) or **Nominal** (fixed dollar) terms via quick presets or the custom form.
* **Dynamic Spending Guardrails:** Toggle **Enable Bear-Market Guardrails** to automatically trim discretionary base withdrawals whenever your real portfolio balance drops below your chosen drawdown floor, restoring full spending once recovered. Live readouts show **Avg Spending Cut %** and **Triggered On % of paths**.
* **Save / Load Plan (`.json`):** Use the **Save Plan** and **Load Plan** buttons in the top bar to download or restore a local `.json` snapshot of your full configuration (sliders, cash flows, guardrails, and selected crises) without writing anything to a server or cloud database.
* **Safe Monthly Spending Solver:** Choose a **Target Success Probability (%)** (default `90%`) and click **Solve Max Safe Monthly Spend** to find the highest sustainable baseline real monthly spending for your current settings (including active cash flows and guardrails).
* **Side-by-Side Scenario Comparison:** Label and click **Pin Current Scenario** (up to 3 scenarios kept in RAM) to compare survival rates and median ending balances with exact deltas against your active sliders.

---

## 5. Using the AI Scenario Analyst

Directly below the Decision Workbench is the **AI Scenario Analyst** card with an integrated **Conversation** feed and a frosted-glass chat bar pinned at the bottom of the screen.

> [!NOTE]
> Choose your model via **AI Analyst Model** under **Advanced Settings** in the left drawer. Embedding-only models (such as `bge-m3` or `qwen3-embedding`) are filtered out automatically. When you ask a "what-if" question in chat, tool-capable models can invoke MEST's local Polars engine (`simulate_what_if`) and display a **Verified Polars What-If** summary directly inside the reply.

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
