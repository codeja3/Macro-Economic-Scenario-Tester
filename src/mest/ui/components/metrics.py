"""KPI metric cards and rolling-cohort extremes banner for the NiceGUI dashboard."""

from nicegui import ui

from mest.core.simulator import SimulationConfig, SimulationResults


def render_metrics_section(config: SimulationConfig, results: SimulationResults) -> None:
    """Renders the airy 5-card real-dollar KPI strip and optional rolling-cohort callout."""
    success_pct = results.success_probability * 100.0
    if results.success_probability >= 0.90:
        status_label, status_cls, accent_cls, value_cls = (
            "Strong",
            "bg-emerald-50 text-emerald-700 border-emerald-200",
            "border-l-4 border-l-emerald-500",
            "text-emerald-700",
        )
    elif results.success_probability >= 0.80:
        status_label, status_cls, accent_cls, value_cls = (
            "Moderate",
            "bg-amber-50 text-amber-700 border-amber-200",
            "border-l-4 border-l-amber-500",
            "text-amber-700",
        )
    else:
        status_label, status_cls, accent_cls, value_cls = (
            "At Risk",
            "bg-rose-50 text-rose-700 border-rose-200",
            "border-l-4 border-l-rose-500",
            "text-rose-600",
        )

    failure_str = (
        f"Month {results.average_failure_month:.1f}"
        if results.average_failure_month > 0
        else "None"
    )

    with ui.row().classes("w-full items-baseline justify-between mb-1"):
        ui.label("Stress Test Overview").classes(
            "text-lg font-semibold tracking-tight text-slate-900"
        )
        ui.label(
            f"{results.num_evaluated_paths:,} paths evaluated · Today's real purchasing power"
        ).classes("text-xs text-slate-500")

    with ui.grid(columns=5).classes("w-full gap-4"):
        # Primary Success Probability card
        with ui.card().classes(f"mest-surface {accent_cls} p-5 gap-2 justify-between"):
            with ui.row().classes("w-full items-center justify-between no-wrap"):
                ui.label("Success Probability").classes(
                    "text-xs font-medium text-slate-500"
                )
                ui.label(status_label).classes(
                    f"text-[11px] font-semibold px-2 py-0.5 rounded-full border {status_cls}"
                )
            ui.label(f"{success_pct:.1f}%").classes(
                f"text-3xl font-bold tracking-tight mest-num {value_cls}"
            )
            ui.label("Paths staying above $0").classes("text-[11px] text-slate-400")

        secondary_cards = [
            (
                "Median End Balance",
                f"${results.median_ending_balance:,.0f}",
                "50th percentile outcome",
                "text-slate-900",
            ),
            (
                "Worst 10% Balance",
                f"${results.percentile_10th_ending_balance:,.0f}",
                "10th percentile downturn",
                "text-rose-600" if results.percentile_10th_ending_balance == 0 else "text-slate-900",
            ),
            (
                "Best 10% Balance",
                f"${results.percentile_90th_ending_balance:,.0f}",
                "90th percentile upside",
                "text-slate-900",
            ),
            (
                "Avg Failure Month",
                failure_str,
                "Mean month of depletion",
                "text-slate-900",
            ),
        ]
        for title, value, subtitle, color_cls in secondary_cards:
            with ui.card().classes("mest-surface p-5 gap-2 justify-between"):
                ui.label(title).classes("text-xs font-medium text-slate-500")
                ui.label(value).classes(
                    f"text-2xl font-bold tracking-tight mest-num {color_cls}"
                )
                ui.label(subtitle).classes("text-[11px] text-slate-400")

    if config.simulation_mode == "historical_rolling" and results.worst_cohort_start_date:
        with ui.row().classes(
            "w-full items-center gap-3 bg-blue-50/80 border border-blue-200/80 rounded-xl px-4 py-3 mt-1"
        ):
            ui.icon("history", size="20px").classes("text-blue-600")
            ui.markdown(
                f"**Historical Rolling Cohorts ({results.num_evaluated_paths:,} start dates):** "
                f"Worst cohort started **{results.worst_cohort_start_date}** · "
                f"Best cohort started **{results.best_cohort_start_date}**."
            ).classes("text-sm text-slate-700")
