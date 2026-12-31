"""KPI metric cards and rolling-cohort extremes banner for the NiceGUI dashboard."""

from nicegui import ui

from mest.core.simulator import SimulationConfig, SimulationResults


def render_metrics_section(config: SimulationConfig, results: SimulationResults) -> None:
    """Renders the 5 real-dollar KPI cards and optional rolling-cohort banner."""
    ui.label("🏁 Stress Test Results (Real Dollars)").classes(
        "text-xl font-bold text-slate-100 mt-2 mb-1"
    )

    success_pct = results.success_probability * 100.0
    success_color = "text-red-400" if results.success_probability < 0.80 else "text-emerald-400"
    failure_str = (
        f"Month {results.average_failure_month:.1f}"
        if results.average_failure_month > 0
        else "N/A"
    )

    cards = [
        ("Success Probability", f"{success_pct:.1f} %", success_color),
        ("Median End Balance", f"${results.median_ending_balance:,.0f}", "text-slate-100"),
        (
            "Worst 10% Balance",
            f"${results.percentile_10th_ending_balance:,.0f}",
            "text-red-400",
        ),
        (
            "Best 10% Balance",
            f"${results.percentile_90th_ending_balance:,.0f}",
            "text-slate-100",
        ),
        ("Avg Failure Month", failure_str, "text-slate-100"),
    ]

    with ui.grid(columns=5).classes("w-full gap-3"):
        for title, value, color_cls in cards:
            with ui.card().classes("mest-metric-card items-center text-center p-4"):
                ui.label(title).classes(
                    "text-xs font-semibold uppercase tracking-wider text-slate-400"
                )
                ui.label(value).classes(f"text-2xl font-bold {color_cls}")

    if config.simulation_mode == "historical_rolling" and results.worst_cohort_start_date:
        with ui.card().classes(
            "w-full bg-indigo-950/60 border border-indigo-500/30 px-4 py-3 mt-2"
        ):
            ui.markdown(
                f"📅 **Historical Rolling Cohorts ({results.num_evaluated_paths:,} actual start dates):** "
                f"Worst cohort started **{results.worst_cohort_start_date}** · "
                f"Best cohort started **{results.best_cohort_start_date}**."
            ).classes("text-sm text-indigo-100")
