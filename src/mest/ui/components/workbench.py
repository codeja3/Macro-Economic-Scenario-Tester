"""Decision Workbench component: Safe Bridge Withdrawal Solver & Scenario Comparison."""

from typing import Any

from nicegui import run, ui
import polars as pl

from mest.core.simulator import SimulationConfig, SimulationResults
from mest.core.solver import solve_safe_bridge_withdrawal
from mest.ui.state import AppState

_COMPARISON_COLUMNS: list[dict[str, Any]] = [
    {"name": "Scenario", "label": "Scenario", "field": "Scenario", "align": "left"},
    {"name": "Mode", "label": "Mode", "field": "Mode", "align": "left"},
    {"name": "Bridge", "label": "Bridge", "field": "Bridge", "align": "left"},
    {"name": "Success", "label": "Success", "field": "Success", "align": "right"},
    {"name": "Delta Success", "label": "Delta Success", "field": "Delta Success", "align": "right"},
    {"name": "Median End", "label": "Median End", "field": "Median End", "align": "right"},
    {"name": "Delta Median", "label": "Delta Median", "field": "Delta Median", "align": "right"},
]


def render_workbench_section(
    state: AppState,
    config: SimulationConfig,
    results: SimulationResults,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the Safe Bridge Withdrawal Solver and Side-by-Side Scenario Comparison."""
    ui.separator().classes("my-4 bg-slate-800")
    ui.label("🧭 Decision Workbench").classes("text-xl font-bold text-slate-100 mb-2")

    with ui.grid(columns=2).classes("w-full gap-4"):
        _render_solver_card(state, config, hist_df)
        _render_comparison_card(state, config, results)


def _render_solver_card(
    state: AppState,
    config: SimulationConfig,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the Safe Bridge Withdrawal Solver card."""
    with ui.card().classes("w-full mest-metric-card p-5 gap-3"):
        ui.label("🎯 Safe Bridge Withdrawal Solver").classes("text-base font-bold text-slate-100")

        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Target Success Probability (%)").classes("text-xs text-slate-300")
            target_badge = ui.label(f"{state.target_success_pct}%").classes(
                "text-xs font-semibold text-indigo-300"
            )

        def _on_target(e: Any) -> None:
            state.target_success_pct = int(e.value)
            target_badge.set_text(f"{state.target_success_pct}%")

        ui.slider(
            min=70, max=100, step=1, value=state.target_success_pct, on_change=_on_target
        ).props("dense color=indigo").classes("w-full")

        @ui.refreshable
        def _solver_output() -> None:
            if config.bridge_duration_months == 0:
                ui.label(
                    "Set Bridge Duration > 0 months to solve for safe bridge spending."
                ).classes("text-xs text-slate-400")
                return
            sr = state.solver_result
            if not sr:
                ui.label(
                    "Click below to binary-search the highest sustainable real bridge spend."
                ).classes("text-xs text-slate-400")
                return
            if sr["feasible"]:
                delta_w = float(sr["max_bridge"]) - float(sr["current_bridge"])
                ui.markdown(
                    f"**Max Safe Bridge Spend:** `${sr['max_bridge']:,.0f}/mo` "
                    f"(`{delta_w:+,.0f}/mo` vs. current) -> **{sr['achieved'] * 100:.1f}%** success "
                    f"(target >= {sr['target'] * 100:.0f}%)."
                ).classes(
                    "text-sm text-emerald-200 bg-emerald-950/60 border border-emerald-500/30 p-3 rounded w-full"
                )
            else:
                ui.markdown(
                    f"Target >= {sr['target'] * 100:.0f}% is not feasible even at `$0/mo` bridge spend "
                    f"(post-bridge withdrawal alone achieves {sr['achieved'] * 100:.1f}%)."
                ).classes(
                    "text-sm text-amber-200 bg-amber-950/60 border border-amber-500/30 p-3 rounded w-full"
                )

        async def _run_solver() -> None:
            solve_btn.disable()
            try:
                solver_out = await run.io_bound(
                    solve_safe_bridge_withdrawal,
                    config,
                    state.target_success_pct / 100.0,
                    hist_df if config.simulation_mode != "stochastic" else None,
                )
                state.solver_result = {
                    "feasible": solver_out.feasible,
                    "max_bridge": solver_out.max_bridge_monthly_withdrawal,
                    "achieved": solver_out.achieved_success_probability,
                    "target": solver_out.target_success_probability,
                    "current_bridge": config.bridge_monthly_withdrawal,
                }
                _solver_output.refresh()
            finally:
                solve_btn.enable()

        solve_btn = ui.button(
            "🎯 Solve Max Safe Bridge Spend", on_click=_run_solver
        ).props("color=indigo no-caps")
        if config.bridge_duration_months == 0:
            solve_btn.disable()

        _solver_output()


def _render_comparison_card(
    state: AppState,
    config: SimulationConfig,
    results: SimulationResults,
) -> None:
    """Renders the RAM-only Side-by-Side Scenario Comparison card."""
    with ui.card().classes("w-full mest-metric-card p-5 gap-3"):
        ui.label("📌 Side-by-Side Scenario Comparison").classes(
            "text-base font-bold text-slate-100"
        )

        label_input = (
            ui.input(label="Scenario Label", value=state.pin_label)
            .props("dense outlined dark")
            .classes("w-full")
        )

        @ui.refreshable
        def _comparison_table() -> None:
            if not state.saved_scenarios:
                ui.label(
                    "Pin up to 3 scenarios in RAM to compare survival rates and ending balances side by side."
                ).classes("text-xs text-slate-400")
                return
            rows = state.build_comparison_rows(config, results)
            ui.table(
                columns=_COMPARISON_COLUMNS,
                rows=rows,
                row_key="Scenario",
            ).props("dense flat bordered dark").classes("w-full text-xs")

        def _pin_current() -> None:
            state.pin_scenario(str(label_input.value or ""), config, results)
            label_input.set_value(state.pin_label)
            _comparison_table.refresh()

        def _clear_all() -> None:
            state.clear_pinned()
            label_input.set_value(state.pin_label)
            _comparison_table.refresh()

        with ui.row().classes("w-full gap-2"):
            ui.button("📌 Pin Current Scenario", on_click=_pin_current).props(
                "color=indigo no-caps"
            )
            ui.button("🗑️ Clear Pinned", on_click=_clear_all).props(
                "outline color=grey no-caps"
            )

        _comparison_table()
