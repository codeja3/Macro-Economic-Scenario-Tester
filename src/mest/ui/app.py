"""NiceGUI + Plotly frontend entrypoint for MEST (Macro-Economic Scenario Tester).

Serves a privacy-first, local-only, airy light-theme multi-tab decumulation
workstation with zero external font/CDN imports, pure-Python Plotly figures,
named historical crisis overlays, Sensitivity Tornado & Year-by-Year Ledger,
opt-in local JSON plan export/import, and native async Ollama streaming via `httpx`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from nicegui import events, ui
import polars as pl

from mest.core.crises import HISTORICAL_CRISES, CrisisOverlayResult, run_crisis_overlays
from mest.core.data_loader import DataLoaderError
from mest.core.simulator import SimulationConfig, SimulationResults
from mest.llm.orchestrator import afetch_ollama_models
from mest.ui.charts import build_percentile_fan_figure, build_sample_paths_figure
from mest.ui.components.analyst import build_analyst_and_chat
from mest.ui.components.diagnostics import render_diagnostics_section
from mest.ui.components.metrics import render_metrics_section
from mest.ui.components.planning import render_planning_section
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
.q-tab-panels {
    background: transparent !important;
}
.q-tab-panel {
    padding: 0 !important;
}
.mest-nav-tabs .q-tab {
    border-radius: 11px;
    min-height: 44px;
    color: #334155;
    font-weight: 600;
    transition: background-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}
.mest-nav-tabs .q-tab:hover:not(.q-tab--active) {
    background: rgba(255, 255, 255, 0.75);
    color: #0f172a;
}
.mest-nav-tabs .q-tab--active {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(29, 78, 216, 0.28);
}
"""


def _render_crisis_summary_strip(overlays: list[CrisisOverlayResult]) -> None:
    """Renders compact outcome badges for each active historical crisis overlay."""
    if not overlays:
        return
    with ui.row().classes("w-full gap-2 flex-wrap pt-1"):
        for ov in overlays:
            badge_cls = (
                "bg-emerald-50 border-emerald-200 text-emerald-900"
                if ov.survived
                else "bg-rose-50 border-rose-200 text-rose-900"
            )
            outcome = (
                f"Survived · ${ov.ending_balance:,.0f}"
                if ov.survived
                else f"Depleted Mo {ov.failure_month}"
            )
            partial_note = f" · {ov.evaluated_months}m data" if ov.is_partial else ""
            with ui.row().classes(
                f"items-center gap-2 border rounded-xl px-3 py-1.5 text-xs mest-num {badge_cls}"
            ):
                ui.html(
                    f'<span style="display:inline-block;width:9px;height:9px;'
                    f'border-radius:9999px;background:{ov.color};"></span>'
                )
                ui.label(f"{ov.label} ({ov.start_date}):").classes("font-semibold")
                ui.label(f"{outcome}{partial_note}")


def _render_trajectory_section(
    state: AppState,
    config: SimulationConfig,
    results: SimulationResults,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the elevated white Portfolio Trajectory Plotly card, crisis overlays, and math guide."""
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
                overlays = run_crisis_overlays(config, hist_df, tuple(state.selected_crises))
                fig = build_percentile_fan_figure(results, crisis_overlays=overlays)
                ui.plotly(fig).classes("w-full")
                _render_crisis_summary_strip(overlays)
                ui.label(
                    f"Shaded bands show P10-P90 (outer) and P25-P75 (inner) real-dollar envelopes "
                    f"across all {results.num_evaluated_paths:,} evaluated paths. "
                    "Solid blue = Median (P50); dotted red = Worst 10% (P10)."
                ).classes("text-xs text-slate-500")
            else:
                fig = build_sample_paths_figure(results)
                ui.plotly(fig).classes("w-full")

        @ui.refreshable
        def render_crisis_pills() -> None:
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                ui.label("Historical Crisis Overlays:").classes(
                    "text-xs font-medium text-slate-500"
                )
                for preset in HISTORICAL_CRISES:
                    active = preset.crisis_id in state.selected_crises

                    def _toggle(cid: str = preset.crisis_id) -> None:
                        if cid in state.selected_crises:
                            state.selected_crises.remove(cid)
                        else:
                            state.selected_crises.append(cid)
                        state.chart_view = "Percentile Fan Chart"
                        render_crisis_pills.refresh()
                        render_chart.refresh()

                    props = (
                        "unelevated dense no-caps size=sm color=blue-7"
                        if active
                        else "outline dense no-caps size=sm color=slate-6"
                    )
                    btn = ui.button(preset.label, on_click=_toggle).props(props).classes(
                        "rounded-full px-3 text-xs"
                    )
                    btn.tooltip(f"{preset.start_date} — {preset.description}")

        render_crisis_pills()
        render_chart()

        with ui.expansion("How the math works", icon="info_outline", value=False).classes(
            "w-full bg-slate-50/80 border border-slate-200/70 rounded-xl text-xs text-slate-600 mt-1"
        ):
            ui.markdown(
                "This simulator runs **vectorized, in-memory real-dollar simulations** using Polars:\n\n"
                "1. **Withdrawal:** Deduct base monthly spending, adjusted by active guardrails "
                "and any COLA or fixed nominal cash-flow streams.\n"
                "2. **Net Real Return:** Nominal return (using exact constant-maturity 10-Yr Treasury "
                "total returns in historical modes) deflated by monthly inflation/CPI and annual fee drag `f`: "
                "`R_real = ((1 + R_nom) / (1 + pi)) * (1 - f)^(1/12) - 1`.\n"
                "3. **Recurrence:** `S_t = max(0, (S_{t-1} - W_t) * (1 + R_real))`."
            ).classes("text-xs text-slate-600 leading-relaxed")


def _build_header(
    drawer: ui.left_drawer,
    state: AppState,
    on_plan_imported: Callable[[], Any],
) -> ui.label:
    """Renders the crisp light top navigation bar with opt-in Save/Load Plan actions."""
    with ui.dialog() as load_dialog, ui.card().classes("mest-surface p-6 w-96 gap-3"):
        ui.label("Load Saved Plan (.json)").classes("text-base font-semibold text-slate-900")
        ui.label(
            "Imports a locally exported MEST plan directly into browser RAM. Nothing is written to disk."
        ).classes("text-xs text-slate-500")

        async def _handle_upload(e: events.UploadEventArguments) -> None:
            try:
                raw_bytes = await e.file.read()
                state.import_plan_json(raw_bytes.decode("utf-8"))
            except (ValueError, TypeError, UnicodeDecodeError) as err:
                ui.notify(f"Could not load plan: {err}", type="negative")
                return
            load_dialog.close()
            on_plan_imported()
            ui.notify("Plan loaded into RAM.", type="positive")

        ui.upload(
            label="Select mest-plan.json",
            auto_upload=True,
            max_file_size=500_000,
            on_upload=_handle_upload,
        ).props("accept=.json flat bordered color=blue-7").classes("w-full")
        with ui.row().classes("w-full justify-end"):
            ui.button("Close", on_click=load_dialog.close).props("flat no-caps color=grey-7")

    def _export_plan() -> None:
        ui.download(state.export_plan_json().encode("utf-8"), filename="mest-plan.json")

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
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.button("Save Plan", icon="download", on_click=_export_plan).props(
                "outline dense no-caps size=sm color=slate-7"
            ).classes("rounded-lg px-3")
            ui.button("Load Plan", icon="upload", on_click=load_dialog.open).props(
                "outline dense no-caps size=sm color=slate-7"
            ).classes("rounded-lg px-3")
            mode_chip = ui.label(
                MODE_LABELS.get(state.simulation_mode, state.simulation_mode)
            ).classes(
                "text-xs font-medium text-blue-700 bg-blue-50 border border-blue-200/80 "
                "px-3 py-1 rounded-full hidden md:inline"
            )
            ui.label("Local-Only · RAM").classes(
                "text-xs font-medium text-slate-500 bg-slate-100 border border-slate-200/80 "
                "px-3 py-1 rounded-full hidden lg:inline"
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
    ctx.recompute()

    @ui.refreshable
    def render_kpi_strip() -> None:
        config, results, _ = ctx.active()
        if ctx.mode_chip is not None:
            ctx.mode_chip.set_text(
                MODE_LABELS.get(config.simulation_mode, config.simulation_mode)
            )
        render_metrics_section(config, results)

    @ui.refreshable
    def render_overview_panel() -> None:
        config, results, _ = ctx.active()
        with ui.column().classes("w-full gap-6 mb-16"):
            _render_trajectory_section(state, config, results, hist_df)
            render_workbench_section(state, config, results, hist_df)

    @ui.refreshable
    def render_planning_panel() -> None:
        _, results, _ = ctx.active()
        with ui.column().classes("w-full gap-6 mb-16"):
            render_planning_section(state, results, _on_params_change)

    @ui.refreshable
    def render_diagnostics_panel() -> None:
        config, results, _ = ctx.active()
        render_diagnostics_section(state, config, results, hist_df)

    def _on_params_change() -> None:
        state.solver_result = None
        state.sensitivity_scan = None
        ctx.recompute()
        render_kpi_strip.refresh()
        render_overview_panel.refresh()
        render_planning_panel.refresh()
        render_diagnostics_panel.refresh()
        ctx.notify_analyst()

    drawer, refresh_sidebar = build_sidebar(
        state,
        hist_df,
        on_params_change=_on_params_change,
        on_model_change=ctx.notify_analyst,
    )

    def _on_plan_imported() -> None:
        refresh_sidebar()
        _on_params_change()

    ctx.mode_chip = _build_header(drawer, state, _on_plan_imported)

    with ui.column().classes("w-full max-w-6xl mx-auto px-6 py-6 gap-6"):
        render_kpi_strip()

        with ui.tabs().props(
            "align=justify inline-label indicator-color=transparent no-caps"
        ).classes(
            "w-full mest-nav-tabs bg-slate-200/80 border border-slate-300/80 rounded-2xl p-1.5"
        ) as nav_tabs:
            tab_overview = ui.tab("overview", label="Overview & Trajectory", icon="show_chart").classes("px-4")
            tab_planning = ui.tab("planning", label="Cash Flows & Guardrails", icon="event_repeat").classes("px-4")
            tab_stress = ui.tab("stress", label="Stress Lab & Ledger", icon="analytics").classes("px-4")
            tab_ai = ui.tab("ai", label="AI Analyst", icon="auto_awesome").classes("px-4")

        with ui.tab_panels(nav_tabs, value=tab_overview, keep_alive=True).classes("w-full"):
            with ui.tab_panel(tab_overview):
                render_overview_panel()
            with ui.tab_panel(tab_planning):
                render_planning_panel()
            with ui.tab_panel(tab_stress):
                render_diagnostics_panel()
            with ui.tab_panel(tab_ai):
                refresh_banner, mount_footer = build_analyst_and_chat(
                    state,
                    hist_df,
                    ctx.active,
                    on_chat_submit=lambda: nav_tabs.set_value(tab_ai),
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
