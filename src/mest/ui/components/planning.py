"""Cash-Flow Timeline (COLA/Nominal) and Dynamic Spending Guardrails NiceGUI cards."""

from collections.abc import Callable
from typing import Any

from nicegui import ui

from mest.core.cashflows import CashFlowEvent, CashFlowKind
from mest.core.simulator import SimulationResults
from mest.ui.components.sidebar import labeled_slider
from mest.ui.state import AppState


def _render_event_row(
    idx: int,
    ev: CashFlowEvent,
    state: AppState,
    on_params_change: Callable[[], Any],
) -> None:
    """Renders one compact cash-flow item row with remove action."""
    is_income = ev.kind == "income"
    kind_cls = (
        "bg-emerald-50 text-emerald-700 border-emerald-200"
        if is_income
        else "bg-rose-50 text-rose-700 border-rose-200"
    )
    is_lump = ev.start_month == ev.end_month
    amt_str = (
        f"${ev.monthly_amount:,.0f} (Mo {ev.start_month})"
        if is_lump
        else f"${ev.monthly_amount:,.0f}/mo (Mo {ev.start_month}-{ev.end_month})"
    )
    adj_str = "COLA" if ev.inflation_adjusted else "Nominal"

    def _remove() -> None:
        if 0 <= idx < len(state.cash_flows):
            state.cash_flows.pop(idx)
            on_params_change()

    with ui.row().classes(
        "w-full items-center justify-between bg-slate-50 border border-slate-200/80 "
        "rounded-xl px-3 py-2 gap-2 no-wrap"
    ):
        with ui.row().classes("items-center gap-2 min-w-0 flex-wrap"):
            ui.label("Income" if is_income else "Expense").classes(
                f"text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full border {kind_cls}"
            )
            ui.label(ev.name).classes("text-xs font-semibold text-slate-800")
            ui.label(amt_str).classes("text-xs text-slate-600 mest-num")
            ui.label(adj_str).classes(
                "text-[10px] font-medium text-slate-500 bg-white border border-slate-200 "
                "px-1.5 py-0.5 rounded"
            )
        ui.button(icon="close", on_click=_remove).props(
            "flat round dense size=xs color=grey-6"
        )


def _render_custom_event_form(
    state: AppState, on_params_change: Callable[[], Any]
) -> None:
    """Renders the collapsible custom CashFlowEvent form."""
    with ui.expansion("Add custom stream or lump sum", icon="add_circle_outline", value=False).classes(
        "w-full bg-slate-50/80 border border-slate-200/70 rounded-xl text-xs text-slate-700"
    ), ui.column().classes("w-full p-2 gap-2"):
        with ui.row().classes("w-full gap-2 no-wrap"):
            name_in = (
                ui.input(label="Label", value="Pension")
                .props("dense outlined bg-color=white")
                .classes("flex-grow")
            )
            kind_in = (
                ui.select(
                    options={"income": "Income (+)", "expense": "Expense (-)"},
                    value="income",
                    label="Type",
                )
                .props("dense outlined bg-color=white")
                .classes("w-36")
            )
        with ui.row().classes("w-full gap-2 no-wrap"):
            amt_in = (
                ui.number(label="Amount ($)", value=2_000, min=1, step=100)
                .props("dense outlined bg-color=white")
                .classes("flex-grow")
            )
            start_in = (
                ui.number(label="Start Mo", value=61, min=1, max=360, step=1, precision=0)
                .props("dense outlined bg-color=white")
                .classes("w-24")
            )
            end_in = (
                ui.number(label="End Mo", value=360, min=1, max=360, step=1, precision=0)
                .props("dense outlined bg-color=white")
                .classes("w-24")
            )
        with ui.row().classes("w-full items-center justify-between"):
            cola_sw = ui.switch("Inflation-adjusted (COLA)", value=True).props(
                "dense color=blue-7"
            )

            def _add_custom() -> None:
                raw_kind = str(kind_in.value or "income")
                kind: CashFlowKind = "income" if raw_kind == "income" else "expense"
                try:
                    ev = CashFlowEvent(
                        name=str(name_in.value or "").strip(),
                        kind=kind,
                        monthly_amount=float(amt_in.value or 0),
                        start_month=int(start_in.value or 1),
                        end_month=int(end_in.value or 1),
                        inflation_adjusted=bool(cola_sw.value),
                    )
                except ValueError as err:
                    ui.notify(str(err), type="warning")
                    return
                state.cash_flows.append(ev)
                on_params_change()

            ui.button("Add Event", icon="add", on_click=_add_custom).props(
                "unelevated color=blue-7 no-caps dense"
            ).classes("rounded-lg px-3")


def _render_cashflows_card(
    state: AppState, on_params_change: Callable[[], Any]
) -> None:
    """Renders the Income Streams & Lumpy Events card."""
    with ui.card().classes("w-full mest-surface p-6 gap-4"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("event_repeat", size="20px").classes("text-blue-600")
                ui.label("Income Streams & Lumpy Events").classes(
                    "text-base font-semibold text-slate-900"
                )

            def _add_preset(ev: CashFlowEvent) -> None:
                state.cash_flows.append(ev)
                on_params_change()

            dur = state.simulation_duration_months
            ss_start = min(61, dur)
            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                ui.button(
                    "+ Social Security",
                    on_click=lambda: _add_preset(
                        CashFlowEvent("Social Security", "income", 2_500.0, ss_start, dur, True)
                    ),
                ).props("outline dense color=blue-7 no-caps size=sm").classes("rounded-full px-2.5")
                ui.button(
                    "+ Mortgage",
                    on_click=lambda: _add_preset(
                        CashFlowEvent("Mortgage", "expense", 1_800.0, 1, min(120, dur), False)
                    ),
                ).props("outline dense color=slate-6 no-caps size=sm").classes("rounded-full px-2.5")
                ui.button(
                    "+ Lump Expense",
                    on_click=lambda: _add_preset(
                        CashFlowEvent("Major Expense", "expense", 40_000.0, min(36, dur), min(36, dur), True)
                    ),
                ).props("outline dense color=slate-6 no-caps size=sm").classes("rounded-full px-2.5")

        if state.cash_flows:
            with ui.column().classes("w-full gap-2"):
                for idx, ev in enumerate(state.cash_flows):
                    _render_event_row(idx, ev, state, on_params_change)
        else:
            ui.label(
                "No custom streams added yet. Use a quick preset above or add Social Security, "
                "pensions, mortgages, or one-time lump sums below."
            ).classes("text-xs text-slate-500")

        _render_custom_event_form(state, on_params_change)


def _render_guardrails_card(
    state: AppState,
    results: SimulationResults,
    on_params_change: Callable[[], Any],
) -> None:
    """Renders the Dynamic Spending Guardrails (Guyton-Klinger) card."""
    with ui.card().classes("w-full mest-surface p-6 gap-4"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("shield", size="20px").classes("text-blue-600")
                ui.label("Dynamic Spending Guardrails").classes(
                    "text-base font-semibold text-slate-900"
                )

            def _on_toggle(e: Any) -> None:
                state.guardrail_enabled = bool(e.value)
                on_params_change()

            ui.switch(
                "Enable Bear-Market Guardrails",
                value=state.guardrail_enabled,
                on_change=_on_toggle,
            ).props("dense color=blue-7")

        ui.label(
            "Automatically trims discretionary base withdrawals whenever your real balance dips "
            "below a drawdown floor, restoring full spending once markets recover."
        ).classes("text-xs text-slate-500 leading-relaxed")

        def _on_dd(val: float) -> None:
            state.guardrail_drawdown_threshold_pct = round(val)
            if state.guardrail_enabled:
                on_params_change()

        def _on_cut(val: float) -> None:
            state.guardrail_withdrawal_cut_pct = round(val)
            if state.guardrail_enabled:
                on_params_change()

        with ui.column().classes("w-full gap-1"):
            labeled_slider(
                "Drawdown Trigger Floor",
                min_val=5,
                max_val=80,
                step=5,
                input_step=1,
                value=state.guardrail_drawdown_threshold_pct,
                fmt=lambda v: f"-{round(v)}% below start",
                tooltip_text="Percentage drop below starting real principal that activates spending cuts.",
                on_change=_on_dd,
            )
            labeled_slider(
                "Temporary Spending Cut",
                min_val=0,
                max_val=50,
                step=5,
                input_step=1,
                value=state.guardrail_withdrawal_cut_pct,
                fmt=lambda v: f"-{round(v)}% base spend",
                tooltip_text="Percentage cut applied to discretionary base monthly spending while below floor.",
                on_change=_on_cut,
            )

        if state.guardrail_enabled:
            with ui.row().classes(
                "w-full items-center justify-between bg-emerald-50 border border-emerald-200 "
                "rounded-xl px-4 py-3 gap-3 flex-wrap"
            ):
                ui.markdown(
                    f"**Avg Spending Cut:** `{results.average_spending_cut_pct:.1f}%` of planned base spend"
                ).classes("text-xs text-emerald-900")
                ui.markdown(
                    f"**Triggered On:** `{results.pct_paths_guardrail_triggered * 100:.1f}%` of paths"
                ).classes("text-xs text-emerald-900")
        else:
            ui.label(
                "Guardrails are currently off (modeling rigid constant real withdrawals)."
            ).classes("text-xs text-slate-400")


def render_planning_section(
    state: AppState,
    results: SimulationResults,
    on_params_change: Callable[[], Any],
) -> None:
    """Renders the Cash Flows & Dynamic Spending Guardrails workspace section."""
    with ui.column().classes("w-full gap-3"):
        with ui.row().classes("w-full items-baseline justify-between"):
            ui.label("Cash Flows & Guardrails").classes(
                "text-lg font-semibold tracking-tight text-slate-900"
            )
            ui.label(
                "Model Social Security, mortgages, lump sums, and bear-market spending flexibility"
            ).classes("text-xs text-slate-500")

        with ui.grid(columns=2).classes("w-full gap-5"):
            _render_cashflows_card(state, on_params_change)
            _render_guardrails_card(state, results, on_params_change)
