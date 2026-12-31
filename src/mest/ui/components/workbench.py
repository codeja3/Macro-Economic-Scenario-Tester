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
    """Renders the airy Decision Workbench (Solver + Side-by-Side Scenario Comparison)."""
    with ui.column().classes("w-full gap-3"):
        with ui.row().classes("w-full items-baseline justify-between"):
            ui.label("Decision Workbench").classes(
                "text-lg font-semibold tracking-tight text-slate-900"
            )
            ui.label("Optimize bridge withdrawals or compare alternative plans side by side").classes(
                "text-xs text-slate-500"
            )

        with ui.grid(columns=2).classes("w-full gap-5"):
            _render_solver_card(state, config, hist_df)
            _render_comparison_card(state, config, results)


def _render_solver_card(
    state: AppState,
    config: SimulationConfig,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the Safe Bridge Withdrawal Solver card."""
    with ui.card().classes("w-full mest-surface p-6 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("track_changes", size="20px").classes("text-blue-600")
            ui.label("Safe Bridge Withdrawal Solver").classes(
                "text-base font-semibold text-slate-900"
            )

        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full justify-between items-center"):
                ui.label("Target Success Probability (%)").classes(
                    "text-xs font-medium text-slate-600"
                )
                target_badge = ui.label(f"{state.target_success_pct}%").classes(
                    "text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-100 "
                    "px-2 py-0.5 rounded-md mest-num"
                )

            def _on_target(e: Any) -> None:
                state.target_success_pct = int(e.value)
                target_badge.set_text(f"{state.target_success_pct}%")

            ui.slider(
                min=70, max=100, step=1, value=state.target_success_pct, on_change=_on_target
            ).props("dense color=blue-7").classes("w-full")

        @ui.refreshable
        def _solver_output() -> None:
            if config.bridge_duration_months == 0:
                ui.label(
                    "Set Bridge Duration > 0 months to solve for safe bridge spending."
                ).classes("text-xs text-slate-500")
                return
            sr = state.solver_result
            if not sr:
                ui.label(
                    "Click below to binary-search the highest sustainable real bridge spend."
                ).classes("text-xs text-slate-500")
                return
            if sr["feasible"]:
                delta_w = float(sr["max_bridge"]) - float(sr["current_bridge"])
                ui.markdown(
                    f"**Max Safe Bridge Spend:** `${sr['max_bridge']:,.0f}/mo` "
                    f"(`{delta_w:+,.0f}/mo` vs. current) -> **{sr['achieved'] * 100:.1f}%** success "
                    f"(target >= {sr['target'] * 100:.0f}%)."
                ).classes(
                    "text-sm text-emerald-900 bg-emerald-50 border border-emerald-200 p-3.5 rounded-xl w-full"
                )
            else:
                ui.markdown(
                    f"Target >= {sr['target'] * 100:.0f}% is not feasible even at `$0/mo` bridge spend "
                    f"(post-bridge withdrawal alone achieves {sr['achieved'] * 100:.1f}%)."
                ).classes(
                    "text-sm text-amber-900 bg-amber-50 border border-amber-200 p-3.5 rounded-xl w-full"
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
            "Solve Max Safe Bridge Spend", icon="auto_fix_high", on_click=_run_solver
        ).props("unelevated color=blue-7 no-caps").classes("rounded-lg font-medium")
        if config.bridge_duration_months == 0:
            solve_btn.disable()

        _solver_output()


def _render_comparison_card(
    state: AppState,
    config: SimulationConfig,
    results: SimulationResults,
) -> None:
    """Renders the RAM-only Side-by-Side Scenario Comparison card."""
    with ui.card().classes("w-full mest-surface p-6 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("compare_arrows", size="20px").classes("text-blue-600")
            ui.label("Side-by-Side Scenario Comparison").classes(
                "text-base font-semibold text-slate-900"
            )

        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            label_input = (
                ui.input(label="Scenario Label", value=state.pin_label)
                .props("dense outlined bg-color=white")
                .classes("flex-grow")
            )

            @ui.refreshable
            def _comparison_table() -> None:
                if not state.saved_scenarios:
                    ui.label(
                        "Pin up to 3 scenarios in RAM to compare survival rates and ending balances side by side."
                    ).classes("text-xs text-slate-500")
                    return
                rows = state.build_comparison_rows(config, results)
                ui.table(
                    columns=_COMPARISON_COLUMNS,
                    rows=rows,
                    row_key="Scenario",
                ).props("dense flat bordered").classes(
                    "w-full text-xs rounded-xl overflow-hidden mest-num"
                )

            def _pin_current() -> None:
                state.pin_scenario(str(label_input.value or ""), config, results)
                label_input.set_value(state.pin_label)
                _comparison_table.refresh()

            def _clear_all() -> None:
                state.clear_pinned()
                label_input.set_value(state.pin_label)
                _comparison_table.refresh()

            ui.button("Pin Current Scenario", icon="push_pin", on_click=_pin_current).props(
                "unelevated color=blue-7 no-caps"
            ).classes("rounded-lg font-medium whitespace-nowrap")
            ui.button("Clear Pinned", on_click=_clear_all).props(
                "outline color=slate-6 no-caps"
            ).classes("rounded-lg whitespace-nowrap")

        _comparison_table()
