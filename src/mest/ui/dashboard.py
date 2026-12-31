"""Reactive frontend dashboard for the Macro-Economic Scenario Tester (MEST).

This module implements the user interface using Streamlit, featuring sidebars
for portfolio decumulation planning, parameter tooltips, percentile fan charts,
historical rolling cohorts, safe bridge withdrawal solving, side-by-side
scenario comparison, and local Ollama LLM orchestration with What-If tool calls.
"""

from pathlib import Path
from typing import Any

import altair as alt
from loguru import logger
import polars as pl
import requests
import streamlit as st

from mest.core.data_loader import DataLoaderError, load_historical_data
from mest.core.simulator import (
    SimulationConfig,
    SimulationMode,
    SimulationResults,
    compute_historical_regime_stats,
    run_simulation,
)
from mest.core.solver import solve_safe_bridge_withdrawal
from mest.llm.classifier import classify_scenario
from mest.llm.orchestrator import (
    OLLAMA_BASE_URL,
    filter_chat_models,
    generate_analysis_stream,
)

DATA_CSV_PATH = Path(__file__).resolve().parents[3] / "data" / "historical_regimes.csv"

MODE_LABELS: dict[SimulationMode, str] = {
    "stochastic": "Monte Carlo Stochastic",
    "historical_bootstrap": "Historical Bootstrap (Block)",
    "historical_rolling": "Historical Rolling Cohorts",
}


@st.cache_data(ttl=30)
def get_ollama_models() -> list[str]:
    """Fetches chat-capable model names from the local Ollama instance (cached for 30s)."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            raw_models = [str(m["name"]) for m in data.get("models", []) if "name" in m]
            return filter_chat_models(raw_models)
    except (requests.RequestException, ValueError, KeyError) as err:
        logger.warning("Could not fetch local Ollama models: {}", err)
    return []


def _format_sub_question_section(existing: str, content: str, *, bold_icon: bool) -> str:
    """Formats a sub-question header appended to an accumulating markdown block."""
    if not existing and not bold_icon:
        return ""
    sep = "\n\n---\n\n" if existing else ""
    label = f"**❓ Sub-Question:** {content}\n\n" if bold_icon else f"**Sub-Question:** {content}\n\n"
    return f"{existing}{sep}{label}"


def _update_optional_block(placeholder: Any, existing: str, content: str) -> str:
    """Appends a sub-question header to an optional block only if it already has content."""
    updated = _format_sub_question_section(existing, content, bold_icon=False)
    if updated:
        placeholder.markdown(updated)
    return updated


def _render_analysis_stream(  # noqa: PLR0913
    prompt: str,
    stats_payload: dict[str, Any],
    model: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
) -> tuple[str, str, str]:
    """Streams CoT, Self-Reflection, What-If tool cards, sub-questions, and response chunks."""
    thought_expander = st.expander("💭 Chain of Thought (CoT)", expanded=False)
    reflection_expander = st.expander("🤔 Self-Reflection (SR)", expanded=False)
    response_container = st.container()

    thought_placeholder = thought_expander.empty()
    reflection_placeholder = reflection_expander.empty()
    response_placeholder = response_container.empty()
    response_placeholder.markdown(f"⏳ *Waiting for `{model}`...*")

    thought_text = ""
    reflection_text = ""
    response_text = ""
    reasoning_notice_shown = False

    for chunk in generate_analysis_stream(
        prompt,
        stats_payload,
        model=model,
        chat_history=chat_history,
        base_config=base_config,
        historical_df=historical_df,
    ):
        chunk_type = chunk["type"]
        content = chunk["content"]
        if chunk_type == "thought":
            thought_text += content
            thought_placeholder.markdown(thought_text)
            if not response_text and not reasoning_notice_shown:
                response_placeholder.markdown(
                    f"💭 *`{model}` is reasoning - expand **Chain of Thought** above to watch live...*"
                )
                reasoning_notice_shown = True
        elif chunk_type == "reflection":
            reflection_text += content
            reflection_placeholder.markdown(reflection_text)
        elif chunk_type == "tool_result":
            prefix = "\n\n" if response_text else ""
            response_text += f"{prefix}> 🧮 **{content}**\n\n"
            response_placeholder.markdown(response_text)
        elif chunk_type == "response":
            response_text += content
            response_placeholder.markdown(response_text)
        elif chunk_type == "sub_question":
            response_text = _format_sub_question_section(response_text, content, bold_icon=True)
            response_placeholder.markdown(response_text)
            thought_text = _update_optional_block(thought_placeholder, thought_text, content)
            reflection_text = _update_optional_block(
                reflection_placeholder, reflection_text, content
            )

    if not response_text.strip():
        response_text = (
            reflection_text.strip()
            or thought_text.strip()
            or f"No response text received from `{model}`. Check that the model supports chat generation."
        )
        response_placeholder.markdown(response_text)

    return response_text, thought_text, reflection_text


def _build_percentile_fan_chart(monthly_percentiles: dict[str, list[float]]) -> Any:
    """Builds a layered Altair P10/P25/P50/P75/P90 shaded fan chart from Polars data."""
    pct_pl = pl.DataFrame(monthly_percentiles)
    base = alt.Chart(pct_pl).encode(x=alt.X("month:Q", title="Month"))

    band_10_90 = base.mark_area(opacity=0.18, color="#6366f1").encode(
        y=alt.Y("p10:Q", title="Real Portfolio Balance ($)"),
        y2="p90:Q",
    )
    band_25_75 = base.mark_area(opacity=0.35, color="#6366f1").encode(
        y="p25:Q",
        y2="p75:Q",
    )
    median_line = base.mark_line(color="#38bdf8", strokeWidth=2.5).encode(
        y="p50:Q",
        tooltip=[
            alt.Tooltip("month:Q", title="Month"),
            alt.Tooltip("p90:Q", title="Best 10% (P90)", format="$,.0f"),
            alt.Tooltip("p75:Q", title="75th Percentile", format="$,.0f"),
            alt.Tooltip("p50:Q", title="Median (P50)", format="$,.0f"),
            alt.Tooltip("p25:Q", title="25th Percentile", format="$,.0f"),
            alt.Tooltip("p10:Q", title="Worst 10% (P10)", format="$,.0f"),
        ],
    )
    p10_line = base.mark_line(color="#ef4444", strokeDash=[5, 4], strokeWidth=1.8).encode(
        y="p10:Q"
    )
    return alt.layer(band_10_90, band_25_75, p10_line, median_line).properties(height=420).interactive()


def _build_sample_paths_chart(monthly_paths: dict[str, list[float]]) -> Any:
    """Builds the 100 sample path Altair line chart purely using Polars."""
    paths_pl = pl.DataFrame(monthly_paths)
    path_cols = [col for col in paths_pl.columns if col != "month"]
    path_statuses = {
        col: "Failed" if monthly_paths[col][-1] == 0.0 else "Success"
        for col in path_cols
    }
    long_pl = paths_pl.unpivot(
        index="month", variable_name="path_id", value_name="balance"
    ).with_columns(
        pl.col("path_id").replace_strict(path_statuses).alias("status")
    )
    return (
        alt.Chart(long_pl)
        .mark_line(opacity=0.45, strokeWidth=1.5)
        .encode(
            x=alt.X("month:Q", title="Month"),
            y=alt.Y("balance:Q", title="Real Portfolio Balance ($)"),
            detail="path_id:N",
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["Success", "Failed"], range=["#3b82f6", "#ef4444"]),
                legend=alt.Legend(title="Path Status"),
            ),
        )
        .properties(height=420)
        .interactive()
    )


# Configure page settings
st.set_page_config(
    page_title="MEST | Decumulation Scenario Tester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Local-only CSS styling (strictly zero external network font requests)
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    h1, h2, h3, [class*="stHeader"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-weight: 800;
    }

    .banner-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        border-radius: 16px;
        padding: 30px;
        margin-bottom: 25px;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3);
    }

    .banner-title {
        background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
    }

    .banner-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-top: 5px;
        margin-bottom: 0;
    }

    .metric-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }

    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 5px;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0;
    }

    .stTooltipIcon {
        color: #6366f1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Banner
st.markdown(
    """
    <div class="banner-container">
        <h1 class="banner-title">MEST</h1>
        <p class="banner-subtitle">Macro-Economic Scenario Tester for Phased Decumulation &amp; Sequence of Returns Risk (SORR)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# CACHED FUNCTIONS FOR PERFORMANCE
# ==========================================
@st.cache_data
def cached_load_data(path: Path) -> pl.DataFrame:
    """Loads historical macroeconomic data with caching."""
    return load_historical_data(path)


@st.cache_data
def cached_run_simulation(
    config: SimulationConfig, _historical_df: pl.DataFrame | None = None
) -> SimulationResults:
    """Runs Monte Carlo / historical decumulation simulation with caching on config hash."""
    return run_simulation(config, _historical_df)


# Ingest data from package-anchored path
try:
    hist_df = cached_load_data(DATA_CSV_PATH)
except DataLoaderError as err:
    logger.error("Failed to load historical data from {}: {}", DATA_CSV_PATH, err)
    st.error(f"Failed to load historical data: {err}")
    st.stop()


# ==========================================
# SIDEBAR CONTROLS (Layout & Inputs)
# ==========================================
st.sidebar.markdown("## 🎯 Decumulation Plan")

starting_principal = st.sidebar.slider(
    "Starting Principal ($)",
    min_value=100_000,
    max_value=5_000_000,
    value=1_000_000,
    step=50_000,
    format="%d",
    help=(
        "The initial value of your investment portfolio at the moment retirement decumulation starts. "
        "All balances and withdrawals are modeled in today's real purchasing-power dollars."
    ),
)

simulation_duration_months = st.sidebar.slider(
    "Simulation Duration (Months)",
    min_value=60,
    max_value=360,
    value=360,
    step=12,
    help="The total length of the stress test. Ranges from 5 years (60 months) to 30 years (360 months).",
)

bridge_duration_months = st.sidebar.slider(
    "Bridge Duration (Months)",
    min_value=0,
    max_value=min(120, simulation_duration_months),
    value=min(60, simulation_duration_months),
    step=6,
    help=(
        "The early retirement phase (e.g. before pension, annuities, or Social Security kicks in). "
        "This is typically a high-withdrawal bridge phase."
    ),
)

bridge_monthly_withdrawal = st.sidebar.slider(
    "Bridge Monthly Withdrawal ($)",
    min_value=0,
    max_value=25_000,
    value=6_000,
    step=250,
    help="The real monthly dollar amount (today's purchasing power) withdrawn during the bridge period.",
)

post_bridge_monthly_withdrawal = st.sidebar.slider(
    "Post-Bridge Monthly Withdrawal ($)",
    min_value=0,
    max_value=25_000,
    value=4_000,
    step=250,
    help=(
        "The real monthly dollar amount (today's purchasing power) withdrawn after the bridge period ends "
        "(e.g., once other stable retirement incomes begin)."
    ),
)

st.sidebar.markdown("---")
st.sidebar.markdown("## 📊 Macroeconomic Parameters")

selected_mode = st.sidebar.selectbox(
    "Simulation Mode",
    options=["stochastic", "historical_bootstrap", "historical_rolling"],
    index=0,
    format_func=lambda x: MODE_LABELS.get(x, x),
    help=(
        "Monte Carlo Stochastic: Unbiased lognormal return draws deflated by expected annual inflation.\n\n"
        "Historical Bootstrap (Block): Resamples contiguous multi-month blocks of paired S&P 500, 10-Yr Treasury, and CPI data.\n\n"
        "Historical Rolling Cohorts: Backtests every actual historical retirement start date since 1871."
    ),
)
if selected_mode == "historical_bootstrap":
    simulation_mode: SimulationMode = "historical_bootstrap"
elif selected_mode == "historical_rolling":
    simulation_mode = "historical_rolling"
else:
    simulation_mode = "stochastic"

bootstrap_block_size_months = 12

if simulation_mode == "stochastic":
    mean_return_annual = (
        st.sidebar.slider(
            "Expected Annual Portfolio Return (%)",
            min_value=-5.0,
            max_value=15.0,
            value=7.0,
            step=0.25,
            format="%.2f",
            help="The expected long-term average annual rate of portfolio growth (arithmetic nominal mean).",
        )
        / 100.0
    )

    volatility_annual = (
        st.sidebar.slider(
            "Expected Annual Portfolio Volatility (%)",
            min_value=0.0,
            max_value=30.0,
            value=12.0,
            step=0.5,
            format="%.1f",
            help=(
                "The expected annual fluctuation (risk) of portfolio returns. Higher volatility represents "
                "greater Sequence of Returns Risk (SORR), which can lead to early depletion even if average returns are good."
            ),
        )
        / 100.0
    )

    inflation_annual = (
        st.sidebar.slider(
            "Expected Annual Inflation (%)",
            min_value=0.0,
            max_value=15.0,
            value=3.0,
            step=0.25,
            format="%.2f",
            help="The expected annual inflation rate used to deflate nominal returns into real purchasing power.",
        )
        / 100.0
    )
    equity_weight = 0.60
else:
    equity_weight = (
        st.sidebar.slider(
            "Equity Allocation (% S&P 500)",
            min_value=0,
            max_value=100,
            value=60,
            step=5,
            help=(
                "Percentage allocated to S&P 500 equities. The remainder is allocated to 10-Year U.S. "
                "Treasury yields, deflated by historical CPI."
            ),
        )
        / 100.0
    )
    if simulation_mode == "historical_bootstrap":
        bootstrap_block_size_months = st.sidebar.slider(
            "Bootstrap Block Size (Months)",
            min_value=1,
            max_value=60,
            value=12,
            step=1,
            help=(
                "Number of consecutive historical months sampled together per block. Larger blocks "
                "(e.g. 12-24 months) preserve real crash streaks and inflation waves; 1 = independent months."
            ),
        )
    mean_return_annual, volatility_annual, inflation_annual = compute_historical_regime_stats(
        hist_df, equity_weight=equity_weight
    )
    mode_desc = (
        f"Historical Bootstrap ({bootstrap_block_size_months}-mo blocks)"
        if simulation_mode == "historical_bootstrap"
        else "Historical Rolling Cohorts (all start dates since 1871)"
    )
    st.sidebar.info(
        f"💡 **{mode_desc} — {equity_weight * 100:.0f}% Equity / {(1 - equity_weight) * 100:.0f}% Bond** "
        f"(empirical annual mean {mean_return_annual * 100:.2f}%, vol {volatility_annual * 100:.1f}%, "
        f"CPI {inflation_annual * 100:.2f}%)."
    )

with st.sidebar.expander("🛠️ Advanced Settings"):
    num_paths = st.slider(
        "Number of Paths",
        min_value=1_000,
        max_value=20_000,
        value=10_000,
        step=1_000,
        help="Number of simulated paths (used in Stochastic and Historical Bootstrap modes).",
    )
    seed = int(
        st.number_input(
            "Random Seed",
            min_value=1,
            value=42,
            step=1,
            help="Seed for the random number generator. Lock this to compare scenarios deterministically.",
        )
    )

    available_models = get_ollama_models()
    if available_models:
        selected_model = st.selectbox(
            "AI Analyst Model",
            options=available_models,
            index=0,
            help="Select the local Ollama chat model (embedding-only models are automatically filtered).",
        )
    else:
        selected_model = st.text_input(
            "AI Analyst Model",
            value="llama3",
            help="Ollama connection failed or no models found. Manually enter model name.",
        )
        st.warning("⚠️ No local Ollama models detected. Ensure Ollama is running.")


# ==========================================
# EXECUTE SIMULATION
# ==========================================
config = SimulationConfig(
    starting_principal=float(starting_principal),
    bridge_duration_months=bridge_duration_months,
    bridge_monthly_withdrawal=float(bridge_monthly_withdrawal),
    post_bridge_monthly_withdrawal=float(post_bridge_monthly_withdrawal),
    simulation_duration_months=simulation_duration_months,
    simulation_mode=simulation_mode,
    mean_return_annual=mean_return_annual,
    volatility_annual=volatility_annual,
    inflation_annual=inflation_annual,
    seed=seed,
    num_paths=num_paths,
    equity_weight=equity_weight,
    bootstrap_block_size_months=bootstrap_block_size_months,
)

with st.spinner("Calculating simulation paths..."):
    results = cached_run_simulation(config, hist_df)


# ==========================================
# SUMMARY METRICS DISPLAY
# ==========================================
st.subheader("🏁 Stress Test Results (Real Dollars)")
m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)

success_str = f"{results.success_probability * 100:.1f} %"
median_str = f"${results.median_ending_balance:,.0f}"
p10_str = f"${results.percentile_10th_ending_balance:,.0f}"
p90_str = f"${results.percentile_90th_ending_balance:,.0f}"
failure_month_str = (
    f"Month {results.average_failure_month:.1f}" if results.average_failure_month > 0 else "N/A"
)

with m_col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-title">Success Probability</p>
            <p class="metric-value" style="color: {'#ef4444' if results.success_probability < 0.8 else '#22c55e'}">{success_str}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-title">Median End Balance</p>
            <p class="metric-value">{median_str}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-title">Worst 10% Balance</p>
            <p class="metric-value" style="color: #ef4444">{p10_str}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col4:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-title">Best 10% Balance</p>
            <p class="metric-value">{p90_str}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col5:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-title">Avg Failure Month</p>
            <p class="metric-value">{failure_month_str}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if simulation_mode == "historical_rolling" and results.worst_cohort_start_date:
    st.info(
        f"📅 **Historical Rolling Cohorts ({results.num_evaluated_paths:,} actual start dates):** "
        f"Worst cohort started **{results.worst_cohort_start_date}** · "
        f"Best cohort started **{results.best_cohort_start_date}**."
    )

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# SIMULATION VISUALIZATION
# ==========================================
regime = classify_scenario(mean_return_annual, volatility_annual, inflation_annual)
stats_payload: dict[str, Any] = {
    "starting_principal": starting_principal,
    "bridge_duration_months": bridge_duration_months,
    "bridge_monthly_withdrawal": bridge_monthly_withdrawal,
    "post_bridge_monthly_withdrawal": post_bridge_monthly_withdrawal,
    "simulation_duration_months": simulation_duration_months,
    "simulation_mode": simulation_mode,
    "mean_return_annual": round(mean_return_annual, 6),
    "volatility_annual": round(volatility_annual, 6),
    "inflation_annual": round(inflation_annual, 6),
    "equity_weight": equity_weight,
    "bootstrap_block_size_months": bootstrap_block_size_months,
    "num_evaluated_paths": results.num_evaluated_paths,
    "worst_cohort_start_date": results.worst_cohort_start_date,
    "best_cohort_start_date": results.best_cohort_start_date,
    "success_probability": results.success_probability,
    "median_ending_balance": results.median_ending_balance,
    "percentile_10th_ending_balance": results.percentile_10th_ending_balance,
    "percentile_90th_ending_balance": results.percentile_90th_ending_balance,
    "average_failure_month": results.average_failure_month,
    "regime_classification": regime,
}

chart_header_col, chart_toggle_col = st.columns([3, 2])
with chart_header_col:
    st.subheader("📉 Real Portfolio Trajectory")
with chart_toggle_col:
    chart_view = st.radio(
        "Chart View",
        options=["Percentile Fan Chart", "100 Sample Paths"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

if chart_view == "Percentile Fan Chart" and results.monthly_percentiles:
    st.altair_chart(_build_percentile_fan_chart(results.monthly_percentiles), width="stretch")
    st.caption(
        "Shaded bands show the **P10-P90** (outer) and **P25-P75** (inner) real-dollar envelopes "
        f"across all **{results.num_evaluated_paths:,}** evaluated paths. Solid cyan = Median (P50); dashed red = Worst 10% (P10)."
    )
else:
    st.altair_chart(_build_sample_paths_chart(results.monthly_paths), width="stretch")

with st.expander("💡 Understanding the Math"):
    st.markdown(
        """
        This simulator runs **vectorized, in-memory real-dollar simulations** using Polars.
        For each month $t$ and path:
        1. **Withdrawal ($W_t$):** Deduct $W_{\\text{bridge}}$ if $t \\le D_{\\text{bridge}}$, else $W_{\\text{post}}$ (in today's real dollars).
        2. **Real Return ($R_{\\text{real}, t}$):** Nominal return $R_{\\text{nom}, t}$ is deflated by monthly inflation/CPI $\\pi_t$: $R_{\\text{real}, t} = (1 + R_{\\text{nom}, t}) / (1 + \\pi_t) - 1$.
        3. **Vectorized Loop:** $S_t = \\max\\bigl(0, (S_{t-1} - W_t) \\times (1 + R_{\\text{real}, t})\\bigr)$.
        """
    )


# ==========================================
# DECISION WORKBENCH: SOLVER & COMPARISON
# ==========================================
st.markdown("---")
st.subheader("🧭 Decision Workbench")
wb_col1, wb_col2 = st.columns(2)

with wb_col1, st.container(border=True):
    st.markdown("#### 🎯 Safe Bridge Withdrawal Solver")
    target_success_pct = st.slider(
        "Target Success Probability (%)",
        min_value=70,
        max_value=100,
        value=90,
        step=1,
        help="Find the maximum real monthly bridge withdrawal that achieves at least this survival rate.",
    )
    if st.button(
        "🎯 Solve Max Safe Bridge Spend",
        key="solve_safe_bridge",
        disabled=bridge_duration_months == 0,
    ):
        solver_out = solve_safe_bridge_withdrawal(
            config,
            target_success=target_success_pct / 100.0,
            historical_df=hist_df if simulation_mode != "stochastic" else None,
        )
        st.session_state["solver_result"] = {
            "feasible": solver_out.feasible,
            "max_bridge": solver_out.max_bridge_monthly_withdrawal,
            "achieved": solver_out.achieved_success_probability,
            "target": solver_out.target_success_probability,
            "current_bridge": float(bridge_monthly_withdrawal),
        }

    if bridge_duration_months == 0:
        st.caption("Set Bridge Duration > 0 months to solve for safe bridge spending.")
    elif st.session_state.get("solver_result"):
        sr = st.session_state["solver_result"]
        if sr["feasible"]:
            delta_w = sr["max_bridge"] - sr["current_bridge"]
            st.success(
                f"**Max Safe Bridge Spend:** `${sr['max_bridge']:,.0f}/mo` "
                f"(`{delta_w:+,.0f}/mo` vs. current) -> **{sr['achieved'] * 100:.1f}%** success "
                f"(target >= {sr['target'] * 100:.0f}%)."
            )
        else:
            st.warning(
                f"Target >= {sr['target'] * 100:.0f}% is not feasible even at `$0/mo` bridge spend "
                f"(post-bridge withdrawal alone achieves {sr['achieved'] * 100:.1f}%)."
            )

with wb_col2, st.container(border=True):
    st.markdown("#### 📌 Side-by-Side Scenario Comparison")
    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = []

    pin_label = st.text_input(
        "Scenario Label",
        value=f"Plan {len(st.session_state['saved_scenarios']) + 1}",
        key="pin_label_input",
    )
    pin_c1, pin_c2 = st.columns(2)
    with pin_c1:
        if st.button("📌 Pin Current Scenario", key="pin_scenario"):
            pinned_list: list[dict[str, Any]] = st.session_state["saved_scenarios"]
            pinned_list.append(
                {
                    "label": pin_label.strip() or f"Plan {len(pinned_list) + 1}",
                    "mode": MODE_LABELS[simulation_mode],
                    "bridge": f"${bridge_monthly_withdrawal:,.0f}/mo ({bridge_duration_months}m)",
                    "post_bridge": f"${post_bridge_monthly_withdrawal:,.0f}/mo",
                    "success_prob": results.success_probability,
                    "median": results.median_ending_balance,
                    "p10": results.percentile_10th_ending_balance,
                }
            )
            st.session_state["saved_scenarios"] = pinned_list[-3:]
    with pin_c2:
        if st.button("🗑️ Clear Pinned", key="clear_pinned"):
            st.session_state["saved_scenarios"] = []

    if st.session_state["saved_scenarios"]:
        rows = [
            {
                "Scenario": "Active (Current)",
                "Mode": MODE_LABELS[simulation_mode],
                "Bridge": f"${bridge_monthly_withdrawal:,.0f}/mo ({bridge_duration_months}m)",
                "Success": f"{results.success_probability * 100:.1f}%",
                "Delta Success": "-",
                "Median End": f"${results.median_ending_balance:,.0f}",
                "Delta Median": "-",
            }
        ]
        for sc in st.session_state["saved_scenarios"]:
            d_succ = (sc["success_prob"] - results.success_probability) * 100.0
            d_med = sc["median"] - results.median_ending_balance
            rows.append(
                {
                    "Scenario": sc["label"],
                    "Mode": sc["mode"],
                    "Bridge": sc["bridge"],
                    "Success": f"{sc['success_prob'] * 100:.1f}%",
                    "Delta Success": f"{d_succ:+.1f} pp",
                    "Median End": f"${sc['median']:,.0f}",
                    "Delta Median": f"${d_med:+,.0f}",
                }
            )
        st.dataframe(pl.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.caption(
            "Pin up to 3 scenarios in RAM to compare survival rates and ending balances side by side."
        )


# ==========================================
# AI SCENARIO ANALYST & CHAT FRAME
# ==========================================
st.markdown("---")
st.subheader("🤖 AI Scenario Analyst")
st.info(
    f"📋 **Deterministic Regime Classification:** {regime} · **Active Model:** `{selected_model}`"
)

if st.button("🚀 Run AI Scenario Analysis", key="run_analysis"):
    baseline_prompt = (
        "Explain what the chosen simulation scenario entails in plain English. "
        "Then, provide a qualitative explanation of the statistical realities calculated by the Polars engine "
        "(the worst, best, and most probable scenarios) and evaluate the vulnerability of the decumulation bridge."
    )
    ans_text, t_text, r_text = _render_analysis_stream(
        baseline_prompt,
        stats_payload,
        model=selected_model,
        base_config=config,
        historical_df=hist_df,
    )
    st.session_state["baseline_analysis"] = {
        "content": ans_text,
        "thought": t_text,
        "reflection": r_text,
    }
elif st.session_state.get("baseline_analysis"):
    baseline = st.session_state["baseline_analysis"]
    if baseline.get("thought"):
        with st.expander("💭 Chain of Thought (CoT)", expanded=False):
            st.markdown(baseline["thought"])
    if baseline.get("reflection"):
        with st.expander("🤔 Self-Reflection (SR)", expanded=False):
            st.markdown(baseline["reflection"])
    st.markdown(baseline["content"])

st.markdown("---")
st.subheader("💬 Chat with LLM Analyst")

if "messages" not in st.session_state:
    st.session_state.messages = []

chat_frame = st.container(border=True)
with chat_frame:
    if not st.session_state.messages:
        st.caption(
            "Ask a question below about the chart, metrics, or a What-If scenario "
            "(tool-capable models automatically run verified Polars simulations; memory stays strictly in RAM)."
        )
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("thought"):
                with st.expander("💭 Thought process"):
                    st.markdown(message["thought"])
            if message.get("reflection"):
                with st.expander("🤔 Self-reflection"):
                    st.markdown(message["reflection"])

# Top-level chat_input stays pinned at the bottom of the viewport
if chat_prompt := st.chat_input("Ask a question about this scenario..."):
    prior_history: list[dict[str, str]] = []
    baseline_saved = st.session_state.get("baseline_analysis")
    if isinstance(baseline_saved, dict) and baseline_saved.get("content"):
        prior_history.append({"role": "assistant", "content": str(baseline_saved["content"])})
    prior_history.extend(st.session_state.messages)

    with chat_frame:
        with st.chat_message("user"):
            st.markdown(chat_prompt)
        st.session_state.messages.append({"role": "user", "content": chat_prompt})

        with st.chat_message("assistant"):
            ans_text, t_text, r_text = _render_analysis_stream(
                chat_prompt,
                stats_payload,
                model=selected_model,
                chat_history=prior_history,
                base_config=config,
                historical_df=hist_df,
            )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": ans_text,
                    "thought": t_text,
                    "reflection": r_text,
                }
            )
