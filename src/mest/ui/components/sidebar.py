"""Airy light-themed left drawer controls for decumulation and macroeconomic settings."""

from collections.abc import Callable
from typing import Any

from nicegui import ui
import polars as pl

from mest.core.simulator import compute_historical_regime_stats
from mest.ui.state import MODE_LABELS, AppState


def labeled_slider(  # noqa: PLR0913
    label: str,
    *,
    min_val: float,
    max_val: float,
    step: float,
    value: float,
    fmt: Callable[[float], str],
    tooltip_text: str,
    on_change: Callable[[float], Any],
    input_step: float | None = None,
    precision: int = 0,
) -> tuple[ui.slider, ui.label]:
    """Renders a labeled slider paired with a synced direct type-in box for exact inputs."""
    syncing = {"active": False}
    fine_step = input_step if input_step is not None else step

    with ui.column().classes("w-full gap-1 mb-3"):
        with ui.row().classes("w-full justify-between items-center no-wrap"):
            lbl = ui.label(label).classes(
                "text-xs font-medium text-slate-700 cursor-help"
            )
            lbl.tooltip(tooltip_text)
            val_badge = ui.label(fmt(value)).classes(
                "text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-100 "
                "px-2 py-0.5 rounded-md mest-num whitespace-nowrap"
            )

        with ui.row().classes("w-full items-center gap-2 no-wrap"):

            def _apply(new_val: float, *, from_slider: bool) -> None:
                clamped = max(min_val, min(max_val, new_val))
                syncing["active"] = True
                try:
                    val_badge.set_text(fmt(clamped))
                    if from_slider:
                        num_input.set_value(
                            round(clamped) if precision == 0 else round(clamped, precision)
                        )
                    else:
                        slider.set_value(clamped)
                finally:
                    syncing["active"] = False
                on_change(clamped)

            def _on_slider(e: Any) -> None:
                if syncing["active"] or e.value is None:
                    return
                _apply(float(e.value), from_slider=True)

            def _on_number(e: Any) -> None:
                if syncing["active"] or e.value is None:
                    return
                try:
                    parsed = float(e.value)
                except (TypeError, ValueError):
                    return
                _apply(parsed, from_slider=False)

            slider = (
                ui.slider(
                    min=min_val, max=max_val, step=step, value=value, on_change=_on_slider
                )
                .props("dense color=blue-7")
                .classes("flex-grow")
            )
            num_input = (
                ui.number(
                    value=round(value) if precision == 0 else round(value, precision),
                    min=min_val,
                    max=max_val,
                    step=fine_step,
                    precision=precision,
                    on_change=_on_number,
                )
                .props(f'dense outlined bg-color=white aria-label="{label}"')
                .classes("w-24 mest-num text-xs")
            )
    return slider, val_badge


_labeled_slider = labeled_slider


def _make_updater(
    state: AppState,
    attr: str,
    cast_fn: Callable[[float], Any],
    *callbacks: Callable[[], Any],
) -> Callable[[float], None]:
    """Builds a typed slider change callback that updates state and fires callbacks."""

    def _update(val: float) -> None:
        setattr(state, attr, cast_fn(val))
        for cb in callbacks:
            cb()

    return _update


def _render_advanced_settings(
    state: AppState,
    on_params_change: Callable[[], Any],
    on_model_change: Callable[[], Any] | None,
) -> None:
    """Renders the collapsible Advanced Settings panel (paths, seed, AI model)."""
    with ui.expansion("Advanced Settings", icon="tune", value=False).classes(
        "w-full bg-slate-50/80 border border-slate-200/70 rounded-xl text-sm text-slate-700"
    ), ui.column().classes("w-full p-2 gap-2"):
        _labeled_slider(
            "Number of Paths",
            min_val=1_000,
            max_val=20_000,
            step=1_000,
            value=state.num_paths,
            fmt=lambda v: f"{int(v):,}",
            tooltip_text="Simulated paths for Stochastic and Historical Bootstrap modes.",
            on_change=_make_updater(state, "num_paths", int, on_params_change),
        )

        def _on_seed_change(e: Any) -> None:
            state.seed = max(1, int(e.value or 42))
            on_params_change()

        ui.number(
            label="Random Seed",
            value=state.seed,
            min=1,
            step=1,
            precision=0,
            on_change=_on_seed_change,
        ).props("dense outlined bg-color=white").classes("w-full")

        def _on_model_select(e: Any) -> None:
            state.selected_model = str(e.value or "llama3")
            if on_model_change is not None:
                on_model_change()

        if state.available_models:
            ui.select(
                options=state.available_models,
                value=state.selected_model,
                label="AI Analyst Model",
                on_change=_on_model_select,
            ).props("dense outlined bg-color=white").classes("w-full")
        else:
            ui.input(
                label="AI Analyst Model",
                value=state.selected_model,
                on_change=_on_model_select,
            ).props("dense outlined bg-color=white").classes("w-full")
            ui.label(
                "No local Ollama models detected. Ensure Ollama is running."
            ).classes("text-xs text-amber-700 bg-amber-50 border border-amber-200 p-2 rounded-lg")


def build_sidebar(
    state: AppState,
    hist_df: pl.DataFrame,
    on_params_change: Callable[[], Any],
    on_model_change: Callable[[], Any] | None = None,
) -> tuple[ui.left_drawer, Callable[[], Any]]:
    """Builds the airy light left parameter drawer bound to per-client AppState."""
    with ui.left_drawer(value=True, bordered=True).classes(
        "bg-white text-slate-800 px-5 py-6 gap-4 border-r border-slate-200/80"
    ).props("width=356") as drawer:

        @ui.refreshable
        def _drawer_body() -> None:
            _render_drawer_body(state, hist_df, on_params_change, on_model_change)

        _drawer_body()

    return drawer, _drawer_body.refresh


def _render_drawer_body(
    state: AppState,
    hist_df: pl.DataFrame,
    on_params_change: Callable[[], Any],
    on_model_change: Callable[[], Any] | None,
) -> None:
    """Renders all left-drawer sliders and selects (refreshable on JSON plan import)."""
    with ui.column().classes("w-full gap-4"):
        with ui.column().classes("w-full gap-1"):
            ui.label("PLAN PARAMETERS").classes(
                "text-[11px] font-semibold uppercase tracking-widest text-slate-400"
            )
            ui.label("Portfolio & Spending").classes(
                "text-sm font-semibold text-slate-900 mb-2"
            )

            _labeled_slider(
                "Starting Principal ($)",
                min_val=100_000,
                max_val=5_000_000,
                step=50_000,
                input_step=1_000,
                value=state.starting_principal,
                fmt=lambda v: f"${v:,.0f}",
                tooltip_text="Initial portfolio value in today's real purchasing-power dollars.",
                on_change=_make_updater(state, "starting_principal", int, on_params_change),
            )

            _labeled_slider(
                "Simulation Duration (Months)",
                min_val=60,
                max_val=360,
                step=12,
                input_step=1,
                value=state.simulation_duration_months,
                fmt=lambda v: f"{int(v)} mo ({int(v) // 12} yr)",
                tooltip_text="Total length of the retirement stress test (60 to 360 months).",
                on_change=_make_updater(state, "simulation_duration_months", int, on_params_change),
            )

            _labeled_slider(
                "Base Monthly Spending ($)",
                min_val=0,
                max_val=25_000,
                step=250,
                input_step=50,
                value=state.monthly_withdrawal,
                fmt=lambda v: f"${v:,.0f}/mo",
                tooltip_text=(
                    "Baseline real monthly retirement spending before layered income streams "
                    "(Social Security, pensions) or lumpy events."
                ),
                on_change=_make_updater(state, "monthly_withdrawal", int, on_params_change),
            )

        ui.separator().classes("bg-slate-200/70")

        with ui.column().classes("w-full gap-1"):
            ui.label("MARKET ENGINE").classes(
                "text-[11px] font-semibold uppercase tracking-widest text-slate-400"
            )
            ui.label("Macroeconomic Assumptions").classes(
                "text-sm font-semibold text-slate-900 mb-2"
            )

            @ui.refreshable
            def _macro_controls() -> None:
                if state.simulation_mode == "stochastic":
                    _labeled_slider(
                        "Expected Annual Portfolio Return (%)",
                        min_val=-5.0,
                        max_val=15.0,
                        step=0.25,
                        input_step=0.05,
                        precision=2,
                        value=state.mean_return_pct,
                        fmt=lambda v: f"{v:.2f}%",
                        tooltip_text="Expected arithmetic nominal annual portfolio return.",
                        on_change=_make_updater(
                            state, "mean_return_pct", float, on_params_change
                        ),
                    )
                    _labeled_slider(
                        "Expected Annual Portfolio Volatility (%)",
                        min_val=0.0,
                        max_val=30.0,
                        step=0.5,
                        input_step=0.1,
                        precision=1,
                        value=state.volatility_pct,
                        fmt=lambda v: f"{v:.1f}%",
                        tooltip_text="Annual return standard deviation (drives Sequence of Returns Risk).",
                        on_change=_make_updater(
                            state, "volatility_pct", float, on_params_change
                        ),
                    )
                    _labeled_slider(
                        "Expected Annual Inflation (%)",
                        min_val=0.0,
                        max_val=15.0,
                        step=0.25,
                        input_step=0.05,
                        precision=2,
                        value=state.inflation_pct,
                        fmt=lambda v: f"{v:.2f}%",
                        tooltip_text="Annual inflation rate used to deflate nominal returns to real dollars.",
                        on_change=_make_updater(
                            state, "inflation_pct", float, on_params_change
                        ),
                    )
                else:
                    _labeled_slider(
                        "Equity Allocation (% S&P 500)",
                        min_val=0,
                        max_val=100,
                        step=5,
                        input_step=1,
                        value=state.equity_weight_pct,
                        fmt=lambda v: f"{int(v)}% Eq / {100 - int(v)}% Bond",
                        tooltip_text=(
                            "S&P 500 weight; remainder allocated to constant-maturity 10-Yr U.S. "
                            "Treasury total returns (coupon + price change), deflated by CPI."
                        ),
                        on_change=_make_updater(
                            state,
                            "equity_weight_pct",
                            int,
                            _macro_controls.refresh,
                            on_params_change,
                        ),
                    )
                    if state.simulation_mode == "historical_bootstrap":
                        _labeled_slider(
                            "Bootstrap Block Size (Months)",
                            min_val=1,
                            max_val=60,
                            step=1,
                            value=state.bootstrap_block_size_months,
                            fmt=lambda v: f"{int(v)} mo",
                            tooltip_text="Consecutive historical months sampled together per block (1 = independent months).",
                            on_change=_make_updater(
                                state, "bootstrap_block_size_months", int, on_params_change
                            ),
                        )
                    emp_ret, emp_vol, emp_inf = compute_historical_regime_stats(
                        hist_df, equity_weight=state.equity_weight_pct / 100.0
                    )
                    min_yr = str(hist_df["date"][0])[:4] if hist_df.height > 0 else "1871"
                    max_yr = str(hist_df["date"][-1])[:4] if hist_df.height > 0 else "2026"
                    ui.label(
                        f"Empirical {min_yr}-{max_yr}: {emp_ret * 100:.2f}% mean · "
                        f"{emp_vol * 100:.1f}% vol · {emp_inf * 100:.2f}% CPI"
                    ).classes(
                        "text-xs text-slate-600 bg-slate-50 border border-slate-200/80 "
                        "px-3 py-2 rounded-lg w-full mest-num"
                    )

            def _on_mode_change(e: Any) -> None:
                state.simulation_mode = e.value
                _macro_controls.refresh()
                on_params_change()

            ui.select(
                options=MODE_LABELS,
                value=state.simulation_mode,
                label="Simulation Mode",
                on_change=_on_mode_change,
            ).props("dense outlined bg-color=white").classes("w-full mb-3")

            _macro_controls()

            _labeled_slider(
                "Annual Portfolio Fee / ER (%)",
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                input_step=0.01,
                precision=2,
                value=state.annual_fee_pct,
                fmt=lambda v: f"{v:.2f}%",
                tooltip_text=(
                    "Annual portfolio expense ratio or advisory fee drag "
                    "(e.g., 0.05% index ETF or 1.00% AUM fee), compounded monthly."
                ),
                on_change=_make_updater(state, "annual_fee_pct", float, on_params_change),
            )

        ui.separator().classes("bg-slate-200/70")
        _render_advanced_settings(state, on_params_change, on_model_change)
