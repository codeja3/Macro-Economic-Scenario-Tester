"""Stress Lab & Ledger NiceGUI component: Sensitivity Tornado & Annual Cash-Flow Ledger."""

from typing import Any

from nicegui import run, ui
import polars as pl

from mest.core.diagnostics import (
    build_annual_ledger,
    ledger_to_csv,
    run_sensitivity_scan,
)
from mest.core.simulator import SimulationConfig, SimulationResults
from mest.ui.charts import build_sensitivity_tornado_figure
from mest.ui.state import AppState

_LEDGER_COLUMNS: list[dict[str, Any]] = [
    {"name": "Year", "label": "Year", "field": "Year", "align": "left"},
    {"name": "Start (P50)", "label": "Start (P50)", "field": "Start (P50)", "align": "right"},
    {"name": "Base Spend", "label": "Base Spend", "field": "Base Spend", "align": "right"},
    {"name": "Incomes", "label": "Incomes", "field": "Incomes", "align": "right"},
    {"name": "Expenses", "label": "Expenses", "field": "Expenses", "align": "right"},
    {"name": "Net W/D", "label": "Net W/D", "field": "Net W/D", "align": "right"},
    {"name": "End (P50)", "label": "End (P50)", "field": "End (P50)", "align": "right"},
    {"name": "End (P10)", "label": "End (P10)", "field": "End (P10)", "align": "right"},
    {"name": "End (P90)", "label": "End (P90)", "field": "End (P90)", "align": "right"},
]


def _render_tornado_card(
    state: AppState,
    config: SimulationConfig,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the Sensitivity Tornado card with async io_bound scan execution."""
    with ui.card().classes("w-full mest-surface p-6 gap-4"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("tornado", size="22px").classes("text-blue-600")
                with ui.column().classes("gap-0"):
                    ui.label("Sensitivity Tornado").classes(
                        "text-lg font-semibold tracking-tight text-slate-900"
                    )
                    ui.label(
                        "Ranks which single assumption moves your Survival Probability the most (±1 step, shared seed)"
                    ).classes("text-xs text-slate-500")

            async def _run_scan() -> None:
                scan_btn.disable()
                try:
                    state.sensitivity_scan = await run.io_bound(
                        run_sensitivity_scan,
                        config,
                        hist_df if config.simulation_mode != "stochastic" else None,
                    )
                    _tornado_output.refresh()
                finally:
                    scan_btn.enable()

            scan_btn = (
                ui.button("Run Sensitivity Scan", icon="analytics", on_click=_run_scan)
                .props("unelevated color=blue-7 no-caps")
                .classes("rounded-lg font-medium px-4")
            )

        @ui.refreshable
        def _tornado_output() -> None:
            scan = state.sensitivity_scan
            if scan is None:
                ui.label(
                    "Click 'Run Sensitivity Scan' above to perturb Spending, Principal, Fees, Horizon, "
                    "and Macro/Equity assumptions and rank your plan's biggest risk drivers."
                ).classes("text-xs text-slate-500")
                return

            if scan.bars:
                top = scan.bars[0]
                with ui.row().classes(
                    "w-full items-center justify-between flex-wrap gap-2 "
                    "bg-blue-50/80 border border-blue-200/80 rounded-xl px-4 py-2.5"
                ):
                    ui.markdown(
                        f"**Top Risk Driver:** {top.lever} "
                        f"(`{top.impact_spread_pp:.1f} pp` swing · "
                        f"{top.low_label}: `{top.delta_low_pp:+.1f} pp` vs. "
                        f"{top.high_label}: `{top.delta_high_pp:+.1f} pp`)"
                    ).classes("text-xs text-slate-800")
                    ui.label(
                        f"Baseline: {scan.baseline_success_probability * 100:.1f}%"
                    ).classes(
                        "text-[11px] font-semibold text-blue-700 bg-white border border-blue-200 "
                        "px-2.5 py-0.5 rounded-full mest-num"
                    )

            fig = build_sensitivity_tornado_figure(scan)
            ui.plotly(fig).classes("w-full")

        _tornado_output()


def _render_ledger_card(
    config: SimulationConfig,
    results: SimulationResults,
) -> None:
    """Renders the auditable Year-by-Year Cash-Flow Ledger table and CSV download."""
    ledger_rows = build_annual_ledger(config, results)
    table_rows = [
        {
            "Year": f"Year {r.year}",
            "Start (P50)": f"${r.start_balance_p50:,.0f}",
            "Base Spend": f"${r.planned_base_spending:,.0f}",
            "Incomes": f"+${r.scheduled_incomes:,.0f}" if r.scheduled_incomes > 0 else "-",
            "Expenses": f"-${r.scheduled_expenses:,.0f}" if r.scheduled_expenses > 0 else "-",
            "Net W/D": f"${r.net_planned_withdrawal:,.0f}",
            "End (P50)": f"${r.end_balance_p50:,.0f}",
            "End (P10)": f"${r.end_balance_p10:,.0f}",
            "End (P90)": f"${r.end_balance_p90:,.0f}",
        }
        for r in ledger_rows
    ]

    def _download_csv() -> None:
        ui.download(
            ledger_to_csv(ledger_rows).encode("utf-8"),
            filename="mest-annual-ledger.csv",
        )

    with ui.card().classes("w-full mest-surface p-6 gap-4 mb-16"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("table_rows", size="22px").classes("text-blue-600")
                with ui.column().classes("gap-0"):
                    ui.label("Year-by-Year Cash-Flow Ledger").classes(
                        "text-lg font-semibold tracking-tight text-slate-900"
                    )
                    ui.label(
                        "Auditable real-dollar annual balances (P50 median, P10 worst 10%, P90 best 10%) and planned cash flows"
                    ).classes("text-xs text-slate-500")

            ui.button("Export CSV", icon="download", on_click=_download_csv).props(
                "outline dense no-caps color=blue-7"
            ).classes("rounded-lg px-3.5 font-medium")

        ui.table(
            columns=_LEDGER_COLUMNS,
            rows=table_rows,
            row_key="Year",
            pagination={"rowsPerPage": 10},
        ).props("dense flat bordered").classes(
            "w-full text-xs rounded-xl overflow-hidden mest-num"
        )


def render_diagnostics_section(
    state: AppState,
    config: SimulationConfig,
    results: SimulationResults,
    hist_df: pl.DataFrame,
) -> None:
    """Renders the Stress Lab & Ledger tab contents."""
    with ui.column().classes("w-full gap-6"):
        _render_tornado_card(state, config, hist_df)
        _render_ledger_card(config, results)
