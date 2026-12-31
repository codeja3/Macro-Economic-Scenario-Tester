"""Airy light-themed left drawer controls for decumulation and macroeconomic settings."""

from collections.abc import Callable
from typing import Any

from nicegui import ui
import polars as pl

from mest.core.simulator import compute_historical_regime_stats
from mest.ui.state import MODE_LABELS, AppState


def _labeled_slider(  # noqa: PLR0913
    label: str,
    *,
    min_val: float,
    max_val: float,
    step: float,
    value: float,
    fmt: Callable[[float], str],
    tooltip_text: str,
    on_change: Callable[[float], Any],
) -> tuple[ui.slider, ui.label]:
    """Renders a clean labeled slider with a crisp pill readout and hover tooltip."""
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

        def _handle(e: Any) -> None:
            new_val = float(e.value)
            val_badge.set_text(fmt(new_val))
            on_change(new_val)

        slider = (
            ui.slider(min=min_val, max=max_val, step=step, value=value, on_change=_handle)
            .props("dense color=blue-7")
            .classes("w-full")
        )
    return slider, val_badge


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
    ).props("width=336") as drawer:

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
            ui.label("Portfolio & Bridge").classes(
                "text-sm font-semibold text-slate-900 mb-2"
            )

            _labeled_slider(
                "Starting Principal ($)",
                min_val=100_000,
                max_val=5_000_000,
                step=50_000,
                value=state.starting_principal,
                fmt=lambda v: f"${v:,.0f}",
                tooltip_text="Initial portfolio value in today's real purchasing-power dollars.",
                on_change=_make_updater(state, "starting_principal", int, on_params_change),
            )

            bridge_slider_ref: dict[str, Any] = {}

            def _on_duration_change(v: float) -> None:
                dur = int(v)
                state.simulation_duration_months = dur
                max_bridge = min(120, dur)
                state.bridge_duration_months = min(state.bridge_duration_months, max_bridge)
                if "slider" in bridge_slider_ref:
                    bridge_slider_ref["slider"].props(f"max={max_bridge}")
                    bridge_slider_ref["slider"].set_value(state.bridge_duration_months)
                    bridge_slider_ref["badge"].set_text(f"{state.bridge_duration_months} mo")
                on_params_change()

            _labeled_slider(
                "Simulation Duration (Months)",
                min_val=60,
                max_val=360,
                step=12,
                value=state.simulation_duration_months,
                fmt=lambda v: f"{int(v)} mo ({int(v) // 12} yr)",
                tooltip_text="Total length of the retirement stress test (60 to 360 months).",
                on_change=_on_duration_change,
            )

            b_slider, b_badge = _labeled_slider(
                "Bridge Duration (Months)",
                min_val=0,
                max_val=min(120, state.simulation_duration_months),
                step=6,
                value=state.bridge_duration_months,
                fmt=lambda v: f"{int(v)} mo",
                tooltip_text="Early retirement high-withdrawal bridge phase before pensions or Social Security.",
                on_change=_make_updater(state, "bridge_duration_months", int, on_params_change),
            )
            bridge_slider_ref["slider"] = b_slider
            bridge_slider_ref["badge"] = b_badge

            _labeled_slider(
                "Bridge Monthly Withdrawal ($)",
                min_val=0,
                max_val=25_000,
                step=250,
                value=state.bridge_monthly_withdrawal,
                fmt=lambda v: f"${v:,.0f}/mo",
                tooltip_text="Real monthly withdrawal during the bridge period.",
                on_change=_make_updater(
                    state, "bridge_monthly_withdrawal", int, on_params_change
                ),
            )

            _labeled_slider(
                "Post-Bridge Monthly Withdrawal ($)",
                min_val=0,
                max_val=25_000,
                step=250,
                value=state.post_bridge_monthly_withdrawal,
                fmt=lambda v: f"${v:,.0f}/mo",
                tooltip_text="Real monthly withdrawal after the bridge period ends.",
                on_change=_make_updater(
                    state, "post_bridge_monthly_withdrawal", int, on_params_change
                ),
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
                        value=state.equity_weight_pct,
                        fmt=lambda v: f"{int(v)}% Eq / {100 - int(v)}% Bond",
                        tooltip_text="S&P 500 weight; remainder allocated to 10-Yr U.S. Treasury yields, deflated by CPI.",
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
                    ui.label(
                        f"Empirical 1871-2023: {emp_ret * 100:.2f}% mean · "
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

        ui.separator().classes("bg-slate-200/70")
        _render_advanced_settings(state, on_params_change, on_model_change)
