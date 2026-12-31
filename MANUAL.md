# MEST User Manual: Macro-Economic Scenario Tester

Welcome to the **Macro-Economic Scenario Tester (MEST)** user manual. MEST is a high-performance, privacy-first, local-first decumulation stress-testing analytics application. It allows you to model custom phased retirement withdrawals (such as early-retirement bridge periods) and stress-test them against stochastic Monte Carlo distributions or 150+ years of historical U.S. economic data.

---

## 1. Prerequisites & Installation

Before running the application, ensure you have the following installed on your machine:
* **Python 3.12+**
* **`uv` Package Manager:** Used to manage virtual environments and dependencies.
* **Ollama (Optional but Recommended):** To use the **AI Scenario Analyst**, ensure you have a local Ollama server running with at least one model pulled (e.g., `llama3` or `gemma4:e2b`). You can download Ollama from [ollama.com](https://ollama.com). The application will dynamically detect and allow you to select any of your pulled models.

### Setup and Dependency Installation
1. Open your terminal and navigate to the project directory:
   ```bash
   cd /path/to/myFinances/mest
   ```
2. Install the package and dependencies inside a virtual environment using `uv`:
   ```bash
   uv sync
   ```
   This will automatically create a `.venv` directory and install `polars`, `numpy`, `streamlit`, `altair`, `requests`, `loguru`, and the development/testing tools.

---

## 2. Running the Application

To start the local Streamlit web server and open the dashboard:
```bash
uv run streamlit run src/mest/ui/dashboard.py
```
This will compile the packages, start the server, and automatically launch the dashboard in your default web browser (typically at [http://localhost:8501](http://localhost:8501)).

---

## 3. Using the Dashboard Sliders

The sidebar contains all parameters to configure your portfolio planning and simulation settings. Hovering over the small **"?"** icon next to any slider displays a description of the parameter.

### 🎯 Decumulation Plan
* **Starting Principal:** The total size of your investment portfolio at the moment retirement starts (e.g. $1,000,000). All balances and withdrawals are modeled in **today's real purchasing-power dollars**.
* **Simulation Duration (Months):** The total length of the retirement test. Ranges from 5 years (60 months) to 30 years (360 months).
* **Bridge Duration (Months):** The duration of your early retirement "bridge" phase (bounded by the simulation duration). This is typically a period where you withdraw more money before other income streams (like pensions, Social Security, or annuities) kick in.
* **Bridge Monthly Withdrawal ($):** The real monthly dollar amount (today's purchasing power) you withdraw during the bridge period.
* **Post-Bridge Monthly Withdrawal ($):** The real monthly dollar amount (today's purchasing power) you withdraw after the bridge period has ended.

### 📊 Macroeconomic Parameters
* **Simulation Mode:**
  * **Monte Carlo Stochastic:** Generates random future returns from an unbiased arithmetic-mean lognormal distribution, deflated monthly by expected inflation into real returns.
  * **Historical Bootstrap (Block):** Resamples contiguous multi-month blocks (default `12` months) with replacement from paired U.S. stock (S&P 500 total return), 10-Year Treasury yields, and CPI inflation dating back to **1871**, preserving real crash streaks and inflation waves.
  * **Historical Rolling Cohorts:** Deterministically backtests every actual historical retirement start date since **1871** for your chosen horizon, displaying the exact **Worst** and **Best** cohort start dates.
* **Expected Annual Portfolio Return (%):** *(Stochastic only)* The expected arithmetic nominal annual return of your portfolio.
* **Expected Annual Portfolio Volatility (%):** *(Stochastic only)* The annual fluctuation (risk) of returns. Higher volatility represents greater **Sequence of Returns Risk (SORR)**—the risk that market drops occur early in retirement, permanently depleting your principal.
* **Expected Annual Inflation (%):** *(Stochastic only)* The annual inflation rate used to deflate nominal returns into real purchasing power.
* **Equity Allocation (% S&P 500):** *(Historical modes)* Percentage allocated to S&P 500 equities (default **60%**, with the remaining **40%** allocated to 10-Year U.S. Treasury yields). Empirical annualized return, volatility, and inflation for the chosen mix are passed automatically to the regime classifier and AI Scenario Analyst.
* **Bootstrap Block Size (Months):** *(Historical Bootstrap only)* Length of contiguous historical blocks (`1–60` months, default `12`). Setting `1` samples independent single months.

### 🛠️ Advanced Settings
* **Number of Paths:** The number of simulated lifetimes in Stochastic and Historical Bootstrap modes (default `10,000`). Historical Rolling Cohorts automatically evaluates every historical start date instead.
* **Random Seed:** A fixed number used to generate random returns in Stochastic and Historical Bootstrap modes. Keeping this constant ensures deterministic comparisons.

---

## 4. Analyzing the Outputs

As soon as you adjust any sidebar parameter, the high-performance Polars engine updates the results in under **0.2 seconds**.

### 🏁 Stress Test Metrics
At the top of the screen, five metrics summarize your portfolio's performance:
1. **Success Probability:** The percentage of simulated paths where your portfolio balance remained above $0 at the end of the simulation. A success rate below 80% will highlight in **red** as a warning.
2. **Median End Balance:** The mid-point outcome (50th percentile). Half of the simulations ended with more than this amount, and half ended with less.
3. **Worst 10% Balance:** The 10th percentile outcome. Represents a severe economic downturn (e.g. a 2008-style crisis).
4. **Best 10% Balance:** The 90th percentile outcome. Represents a highly favorable market boom.
5. **Avg Failure Month:** The average month at which depleted portfolios hit $0 (calculated only for paths that failed). Helps identify how early your money might run out.

*(In **Historical Rolling Cohorts** mode, a banner directly below the metric cards also displays the total number of historical start dates evaluated along with the exact **Worst** and **Best** cohort start dates.)*

### 📉 Real Portfolio Trajectory & Decision Workbench
* **Chart View Toggle:** Switch between the default **Percentile Fan Chart** (`P10–P90` outer band, `P25–P75` inner band, solid cyan `P50` median, dashed red `P10` downside) and **100 Sample Paths** (blue surviving paths vs. red depleted paths). Scroll to zoom, drag to pan, double-click to reset.
* **🎯 Safe Bridge Withdrawal Solver:** Choose a **Target Success Probability (%)** (default `90%`) and click **Solve Max Safe Bridge Spend** to find the highest sustainable real monthly bridge withdrawal for your current settings.
* **📌 Side-by-Side Scenario Comparison:** Label and click **Pin Current Scenario** (up to 3 scenarios kept in RAM) to compare survival rates and median ending balances with exact deltas against your active sliders.

---

## 5. Using the AI Scenario Analyst

Directly below the Decision Workbench is the **AI Scenario Analyst** section and the **Chat with LLM Analyst** frame (with the chat input pinned at the bottom of the screen).

> [!NOTE]
> Choose your model via **AI Analyst Model** under **🛠️ Advanced Settings** in the sidebar. Embedding-only models (such as `bge-m3` or `qwen3-embedding`) are filtered out automatically. When you ask a "what-if" question in chat, tool-capable models can invoke MEST's local Polars engine (`simulate_what_if`) and display a **🧮 Verified Polars What-If** summary directly inside the reply.

### 🚀 Running the Baseline Analysis
1. Click the **"Run AI Scenario Analysis"** button.
2. The application will query your local Ollama server and show live status updates while the model thinks. You will see the assistant's reasoning stream dynamically:
   * **Chain of Thought (CoT):** Displays step-by-step financial reasoning (including Ollama's native `"thinking"` stream for reasoning models like `gemma4`) under the `💭 Chain of Thought` expander.
   * **Self-Reflection (SR):** Displays the self-reflection steps under the `🤔 Self-Reflection` expander, where the model checks its calculations for errors or fallacies.
   * **Narrative:** The final plain-English translation of your scenario settings and statistical realities is streamed directly below the button and stays visible while you chat.

### 💬 Chatting with the LLM Analyst
Directly below the baseline analysis is the **Chat with LLM Analyst** frame, with the **"Ask a question about this scenario..."** input box pinned at the bottom of the screen:
* Ask follow-up questions like: *"Why does this portfolio fail?"* or *"How would increasing the bridge period by 2 years affect my worst-case scenario?"*
* Follow-up questions automatically include both the saved baseline analysis and prior conversation turns so you can iterate naturally.
* **Privacy Check:** All chat histories are stored strictly in your computer's RAM (`st.session_state`) and are never written to disk or sent to external cloud servers.
