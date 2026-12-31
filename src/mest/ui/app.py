"""NiceGUI + Plotly frontend entrypoint for MEST (Macro-Economic Scenario Tester).

Serves a privacy-first, local-only, airy light-theme reactive decumulation
workbench with zero external font/CDN imports, pure-Python Plotly figures,
and native async Ollama streaming via `httpx`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from nicegui import ui
import polars as pl

from mest.core.data_loader import DataLoaderError
from mest.core.simulator import SimulationConfig, SimulationResults
from mest.llm.orchestrator import afetch_ollama_models
from mest.ui.charts import build_percentile_fan_figure, build_sample_paths_figure
from mest.ui.components.analyst import build_analyst_and_chat
from mest.ui.components.metrics import render_metrics_section
from mest.ui.components.sidebar import build_sidebar
from mest.ui.components.workbench import render_workbench_section
from mest.ui.state import MODE_LABELS, AppState, get_cached_simulation, get_historical_data

_LOCAL_CSS = """
body, .q-page, .nicegui-content {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #f7f9fc;
    color: #0f172a;
    -webkit-font-smoothing: antialiased;
}
.mest-surface {
    background: #ffffff;
    border: 1px solid #e5e9f2;
    border-radius: 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03);
}
.mest-num {
    font-variant-numeric: tabular-nums;
}
.q-card {
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
}
"""


def _render_trajectory_section(state: AppState, results: SimulationResults) -> None:
    """Renders the elevated white Portfolio Trajectory Plotly card, toggle, and math guide."""
    with ui.card().classes("w-full mest-surface p-6 gap-3"):
        with ui.row().classes("w-full justify-between items-center flex-wrap gap-3"):
            with ui.column().classes("gap-0"):
                ui.label("Portfolio Trajectory").classes(
                    "text-lg font-semibold tracking-tight text-slate-900"
                )
                ui.label(
                    "Projected inflation-adjusted balance across your retirement horizon"
                ).classes("text-xs text-slate-500")

            def _on_chart_view(e: Any) -> None:
                state.chart_view = str(e.value)
                render_chart.refresh()

            ui.toggle(
                ["Percentile Fan Chart", "100 Sample Paths"],
                value=state.chart_view,
                on_change=_on_chart_view,
            ).props(
                "dense no-caps unelevated color=grey-2 text-color=grey-8 "
                "toggle-color=blue-7 toggle-text-color=white"
            ).classes("rounded-lg border border-slate-200")

        @ui.refreshable
        def render_chart() -> None:
            if state.chart_view == "Percentile Fan Chart" and results.monthly_percentiles:
                fig = build_percentile_fan_figure(results)
                ui.plotly(fig).classes("w-full")
                ui.label(
                    f"Shaded bands show P10-P90 (outer) and P25-P75 (inner) real-dollar envelopes "
                    f"across all {results.num_evaluated_paths:,} evaluated paths. "
                    "Solid blue = Median (P50); dotted red = Worst 10% (P10)."
                ).classes("text-xs text-slate-500")
            else:
                fig = build_sample_paths_figure(results)
                ui.plotly(fig).classes("w-full")

        render_chart()

        with ui.expansion("How the math works", icon="info_outline", value=False).classes(
            "w-full bg-slate-50/80 border border-slate-200/70 rounded-xl text-xs text-slate-600 mt-1"
        ):
            ui.markdown(
                "This simulator runs **vectorized, in-memory real-dollar simulations** using Polars:\n\n"
                "1. **Withdrawal:** Deduct bridge spend if `t <= D_bridge`, else post-bridge spend (real dollars).\n"
                "2. **Real Return:** Nominal return deflated by monthly inflation/CPI: "
                "`R_real = (1 + R_nom) / (1 + pi) - 1`.\n"
                "3. **Recurrence:** `S_t = max(0, (S_{t-1} - W_t) * (1 + R_real))`."
            ).classes("text-xs text-slate-600 leading-relaxed")


def _build_header(drawer: ui.left_drawer, state: AppState) -> ui.label:
    """Renders the crisp light top navigation bar and returns the active mode chip label."""
    with ui.header(elevated=False).classes(
        "bg-white/95 backdrop-blur border-b border-slate-200/90 text-slate-900 px-6 py-3"
    ), ui.row().classes("w-full items-center justify-between no-wrap"):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.button(icon="menu", on_click=drawer.toggle).props(
                "flat round dense color=grey-8"
            )
            with ui.row().classes("items-baseline gap-2.5"):
                ui.label("MEST").classes(
                    "text-xl font-bold tracking-tight text-slate-900"
                )
                ui.label("Macro-Economic Scenario Tester").classes(
                    "text-xs font-medium text-slate-400 hidden sm:inline"
                )
        with ui.row().classes("items-center gap-2"):
            mode_chip = ui.label(
                MODE_LABELS.get(state.simulation_mode, state.simulation_mode)
            ).classes(
                "text-xs font-medium text-blue-700 bg-blue-50 border border-blue-200/80 "
                "px-3 py-1 rounded-full"
            )
            ui.label("Local-Only · RAM").classes(
                "text-xs font-medium text-slate-500 bg-slate-100 border border-slate-200/80 "
                "px-3 py-1 rounded-full"
            )
    return mode_chip


@dataclass
class _PageContext:
    """Holds per-client reactive context for one NiceGUI page session."""

    state: AppState
    hist_df: pl.DataFrame
    latest: tuple[SimulationConfig, SimulationResults, dict[str, Any]] | None = None
    mode_chip: ui.label | None = None
    refresh_analyst: Callable[[], Any] | None = None

    def recompute(self) -> tuple[SimulationConfig, SimulationResults, dict[str, Any]]:
        cfg = self.state.build_config(self.hist_df)
        res = get_cached_simulation(cfg)
        payload = self.state.build_stats_payload(cfg, res)
        self.latest = (cfg, res, payload)
        return cfg, res, payload

    def active(self) -> tuple[SimulationConfig, SimulationResults, dict[str, Any]]:
        return self.latest if self.latest is not None else self.recompute()

    def notify_analyst(self) -> None:
        if self.refresh_analyst is not None:
            self.refresh_analyst()


async def build_dashboard_page() -> None:
    """Renders one isolated per-client MEST NiceGUI page (all session state in RAM)."""
    ui.dark_mode(False)
    ui.add_head_html(f"<style>{_LOCAL_CSS}</style>")

    try:
        hist_df = get_historical_data()
    except DataLoaderError as err:
        logger.error("Failed to load historical data: {}", err)
        ui.label(f"Failed to load historical data: {err}").classes(
            "text-rose-700 bg-rose-50 border border-rose-200 rounded-xl text-base p-6 m-6"
        )
        return

    state = AppState()
    models = await afetch_ollama_models()
    state.available_models = models
    if models:
        state.selected_model = models[0]

    ctx = _PageContext(state=state, hist_df=hist_df)

    @ui.refreshable
    def render_main_content() -> None:
        config, results, _ = ctx.recompute()
        if ctx.mode_chip is not None:
            ctx.mode_chip.set_text(
                MODE_LABELS.get(config.simulation_mode, config.simulation_mode)
            )
        render_metrics_section(config, results)
        _render_trajectory_section(state, results)
        render_workbench_section(state, config, results, hist_df)
        ctx.notify_analyst()

    def _on_params_change() -> None:
        state.solver_result = None
        render_main_content.refresh()

    drawer = build_sidebar(
        state,
        hist_df,
        on_params_change=_on_params_change,
        on_model_change=ctx.notify_analyst,
    )
    ctx.mode_chip = _build_header(drawer, state)

    with ui.column().classes("w-full max-w-6xl mx-auto px-6 py-7 gap-7"):
        render_main_content()
        refresh_banner, mount_footer = build_analyst_and_chat(
            state, hist_df, ctx.active
        )
        ctx.refresh_analyst = refresh_banner

    mount_footer()


def main() -> None:
    """CLI entrypoint launching the local-only NiceGUI MEST dashboard (`uv run mest`)."""
    ui.run(
        build_dashboard_page,
        host="127.0.0.1",
        port=8501,
        title="MEST | Decumulation Scenario Tester",
        dark=False,
        reload=False,
        show=False,
    )


if __name__ == "__main__":
    main()
