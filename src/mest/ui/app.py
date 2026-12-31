"""NiceGUI + Plotly frontend entrypoint for MEST (Macro-Economic Scenario Tester).

Serves a privacy-first, local-only reactive decumulation workbench with zero
external font/CDN imports, pure-Python Plotly figures, and native async Ollama
streaming via `httpx`.
"""

from typing import Any

from loguru import logger
from nicegui import ui

from mest.core.data_loader import DataLoaderError
from mest.core.simulator import SimulationConfig, SimulationResults
from mest.llm.orchestrator import afetch_ollama_models
from mest.ui.charts import build_percentile_fan_figure, build_sample_paths_figure
from mest.ui.components.analyst import build_analyst_and_chat
from mest.ui.components.metrics import render_metrics_section
from mest.ui.components.sidebar import build_sidebar
from mest.ui.components.workbench import render_workbench_section
from mest.ui.state import AppState, get_cached_simulation, get_historical_data

_LOCAL_CSS = """
body, .q-page, .nicegui-content {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #0b1120;
    color: #f1f5f9;
}
.mest-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    box-shadow: 0 4px 28px rgba(0, 0, 0, 0.35);
}
.mest-title {
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.mest-metric-card {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
}
"""


def _render_trajectory_section(state: AppState, results: SimulationResults) -> None:
    """Renders the Real Portfolio Trajectory Plotly chart, view toggle, and math explainer."""
    with ui.row().classes("w-full justify-between items-center mt-4 mb-1"):
        ui.label("📉 Real Portfolio Trajectory").classes("text-xl font-bold text-slate-100")

        def _on_chart_view(e: Any) -> None:
            state.chart_view = str(e.value)
            render_chart.refresh()

        ui.toggle(
            ["Percentile Fan Chart", "100 Sample Paths"],
            value=state.chart_view,
            on_change=_on_chart_view,
        ).props("dense no-caps toggle-color=indigo")

    @ui.refreshable
    def render_chart() -> None:
        if state.chart_view == "Percentile Fan Chart" and results.monthly_percentiles:
            fig = build_percentile_fan_figure(results)
            ui.plotly(fig).classes("w-full")
            ui.label(
                f"Shaded bands show P10-P90 (outer) and P25-P75 (inner) real-dollar envelopes "
                f"across all {results.num_evaluated_paths:,} evaluated paths. "
                "Solid cyan = Median (P50); dashed red = Worst 10% (P10)."
            ).classes("text-xs text-slate-400")
        else:
            fig = build_sample_paths_figure(results)
            ui.plotly(fig).classes("w-full")

    render_chart()

    with ui.expansion("💡 Understanding the Math", value=False).classes(
        "w-full bg-slate-900/50 rounded mt-2"
    ):
        ui.markdown(
            "This simulator runs **vectorized, in-memory real-dollar simulations** using Polars:\n\n"
            "1. **Withdrawal:** Deduct bridge spend if `t <= D_bridge`, else post-bridge spend (real dollars).\n"
            "2. **Real Return:** Nominal return deflated by monthly inflation/CPI: "
            "`R_real = (1 + R_nom) / (1 + pi) - 1`.\n"
            "3. **Recurrence:** `S_t = max(0, (S_{t-1} - W_t) * (1 + R_real))`."
        ).classes("text-sm text-slate-300")


async def build_dashboard_page() -> None:
    """Renders one isolated per-client MEST NiceGUI page (all session state in RAM)."""
    ui.dark_mode(True)
    ui.add_head_html(f"<style>{_LOCAL_CSS}</style>")

    try:
        hist_df = get_historical_data()
    except DataLoaderError as err:
        logger.error("Failed to load historical data: {}", err)
        ui.label(f"Failed to load historical data: {err}").classes("text-red-400 text-lg p-6")
        return

    state = AppState()
    models = await afetch_ollama_models()
    state.available_models = models
    if models:
        state.selected_model = models[0]

    latest_ctx: dict[str, Any] = {}
    analyst_refresh_ref: dict[str, Any] = {}

    def _compute_active_context() -> tuple[SimulationConfig, SimulationResults, dict[str, Any]]:
        cfg = state.build_config(hist_df)
        res = get_cached_simulation(cfg)
        payload = state.build_stats_payload(cfg, res)
        latest_ctx["tuple"] = (cfg, res, payload)
        return cfg, res, payload

    def _get_active_context() -> tuple[SimulationConfig, SimulationResults, dict[str, Any]]:
        if "tuple" not in latest_ctx:
            return _compute_active_context()
        cfg, res, payload = latest_ctx["tuple"]
        return cfg, res, payload

    @ui.refreshable
    def render_main_content() -> None:
        config, results, _ = _compute_active_context()
        render_metrics_section(config, results)
        _render_trajectory_section(state, results)
        render_workbench_section(state, config, results, hist_df)

        if "refresh" in analyst_refresh_ref:
            analyst_refresh_ref["refresh"]()

    def _on_params_change() -> None:
        state.solver_result = None
        render_main_content.refresh()

    build_sidebar(state, hist_df, on_params_change=_on_params_change)

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
        with ui.card().classes("w-full mest-banner p-6"):
            ui.label("MEST").classes("text-4xl font-extrabold mest-title")
            ui.label(
                "Macro-Economic Scenario Tester for Phased Decumulation & Sequence of Returns Risk (SORR)"
            ).classes("text-sm text-slate-400")

        render_main_content()
        refresh_banner, mount_footer = build_analyst_and_chat(
            state, hist_df, _get_active_context
        )
        analyst_refresh_ref["refresh"] = refresh_banner

    mount_footer()


def main() -> None:
    """CLI entrypoint launching the local-only NiceGUI MEST dashboard (`uv run mest`)."""
    ui.run(
        build_dashboard_page,
        host="127.0.0.1",
        port=8501,
        title="MEST | Decumulation Scenario Tester",
        dark=True,
        reload=False,
        show=False,
    )


if __name__ == "__main__":
    main()
