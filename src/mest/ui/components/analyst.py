"""Async streaming AI Analyst & floating light footer Chat Frame for NiceGUI."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nicegui import ui
import polars as pl

from mest.core.simulator import SimulationConfig, SimulationResults
from mest.llm.orchestrator import astream_analysis
from mest.ui.state import AppState

_BASELINE_PROMPT = (
    "Explain what the chosen simulation scenario entails in plain English. "
    "Then, provide a qualitative explanation of the statistical realities calculated by the Polars engine "
    "(the worst, best, and most probable scenarios) and evaluate Sequence of Returns Risk and cash-flow vulnerabilities."
)


def _append_sub_q(existing: str, content: str, *, include_empty: bool) -> str:
    """Appends a sub-question header to an accumulating markdown block."""
    if not existing and not include_empty:
        return ""
    sep = "\n\n---\n\n" if existing else ""
    return f"{existing}{sep}**Sub-Question:** {content}\n\n"


def _create_reasoning_dialog(
    model_label: str,
    initial_thought: str = "",
    initial_reflection: str = "",
) -> tuple[ui.dialog, ui.markdown, ui.markdown]:
    """Creates a clean pop-up modal uniting Chain of Thought and Self-Reflection under Reasoning."""
    with ui.dialog() as dialog, ui.card().classes(
        "mest-surface p-6 w-[680px] max-w-[92vw] max-h-[82vh] overflow-y-auto gap-4"
    ):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("psychology", size="20px").classes("text-blue-600")
                with ui.column().classes("gap-0"):
                    ui.label("Reasoning").classes("text-base font-semibold text-slate-900")
                    ui.label(f"Model: {model_label}").classes("text-[11px] text-slate-400")
            ui.button(icon="close", on_click=dialog.close).props(
                "flat round dense size=sm color=grey-7"
            )

        ui.separator().classes("bg-slate-200/80")

        with ui.column().classes("w-full gap-1.5"):
            ui.label("CHAIN OF THOUGHT").classes(
                "text-[11px] font-semibold uppercase tracking-widest text-slate-400"
            )
            thought_md = ui.markdown(
                initial_thought or "*No chain-of-thought tokens emitted.*"
            ).classes(
                "text-xs text-slate-700 leading-relaxed bg-slate-50 border border-slate-200/80 "
                "rounded-xl p-3.5 w-full"
            )

        with ui.column().classes("w-full gap-1.5"):
            ui.label("SELF-REFLECTION").classes(
                "text-[11px] font-semibold uppercase tracking-widest text-slate-400"
            )
            reflection_md = ui.markdown(
                initial_reflection or "*No self-reflection tokens emitted.*"
            ).classes(
                "text-xs text-slate-700 leading-relaxed bg-slate-50 border border-slate-200/80 "
                "rounded-xl p-3.5 w-full"
            )

    return dialog, thought_md, reflection_md


@dataclass
class _StreamState:
    """Accumulates live CoT, Self-Reflection, and Response markdown streams."""

    model: str
    thought_md: ui.markdown
    reflection_md: ui.markdown
    response_md: ui.markdown
    reasoning_btn: ui.button
    thought: str = ""
    reflection: str = ""
    response: str = ""
    reasoning_notice_shown: bool = False

    def apply(self, chunk_type: str, content: str) -> None:
        """Applies one typed stream chunk and pushes live markdown updates."""
        if chunk_type == "thought":
            self.thought += content
            self.thought_md.set_content(self.thought)
            self.reasoning_btn.set_visibility(True)
            if not self.response and not self.reasoning_notice_shown:
                self.response_md.set_content(
                    f"*`{self.model}` is reasoning — click **Reasoning** to watch live...*"
                )
                self.reasoning_notice_shown = True
        elif chunk_type == "reflection":
            self.reflection += content
            self.reflection_md.set_content(self.reflection)
            self.reasoning_btn.set_visibility(True)
        elif chunk_type == "tool_result":
            prefix = "\n\n" if self.response else ""
            self.response += f"{prefix}> **{content}**\n\n"
            self.response_md.set_content(self.response)
        elif chunk_type == "response":
            self.response += content
            self.response_md.set_content(self.response)
        elif chunk_type == "sub_question":
            self._append_sub_question(content)

    def _append_sub_question(self, content: str) -> None:
        self.response = _append_sub_q(self.response, content, include_empty=True)
        self.response_md.set_content(self.response)
        self.thought = _append_sub_q(self.thought, content, include_empty=False)
        if self.thought:
            self.thought_md.set_content(self.thought)
        self.reflection = _append_sub_q(self.reflection, content, include_empty=False)
        if self.reflection:
            self.reflection_md.set_content(self.reflection)

    def finalize(self) -> tuple[str, str, str]:
        """Guarantees a non-blank final response even for thought-only models."""
        if not self.response.strip():
            self.response = (
                self.reflection.strip()
                or self.thought.strip()
                or f"No response text received from `{self.model}`. Check that the model supports chat generation."
            )
            self.response_md.set_content(self.response)
        return self.response, self.thought, self.reflection


async def _stream_into_card(  # noqa: PLR0913
    container: ui.column,
    prompt: str,
    stats_payload: dict[str, Any],
    model: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
) -> tuple[str, str, str]:
    """Asynchronously streams response into a NiceGUI column with a discreet Reasoning modal."""
    reasoning_dialog, thought_md, reflection_md = _create_reasoning_dialog(model)

    with container:
        response_md = ui.markdown(f"*Waiting for `{model}`...*").classes(
            "text-sm text-slate-800 leading-relaxed w-full"
        )
        with ui.row().classes("w-full justify-end"):
            reasoning_btn = (
                ui.button("Reasoning", icon="psychology", on_click=reasoning_dialog.open)
                .props("flat dense no-caps size=sm color=slate-6")
                .classes("rounded-full px-2.5 text-xs text-slate-500 hover:text-blue-700")
            )
            reasoning_btn.set_visibility(False)

    stream = _StreamState(model, thought_md, reflection_md, response_md, reasoning_btn)
    async for chunk in astream_analysis(
        prompt,
        stats_payload,
        model=model,
        chat_history=chat_history,
        base_config=base_config,
        historical_df=historical_df,
    ):
        stream.apply(chunk["type"], chunk["content"])

    return stream.finalize()


def _render_saved_message(msg: dict[str, str], model_label: str = "Ollama") -> None:
    """Renders one persisted user or assistant message bubble inside the chat container."""
    is_user = msg.get("role") == "user"
    card_cls = (
        "bg-blue-50/80 border-blue-200/80 ml-8"
        if is_user
        else "bg-white border-slate-200/90 mr-8"
    )
    badge = "You" if is_user else "MEST Analyst"
    badge_cls = "text-blue-700" if is_user else "text-slate-500"
    has_reasoning = bool(msg.get("thought") or msg.get("reflection"))
    dialog = (
        _create_reasoning_dialog(
            model_label,
            initial_thought=msg.get("thought", ""),
            initial_reflection=msg.get("reflection", ""),
        )[0]
        if has_reasoning
        else None
    )

    with ui.card().classes(f"w-full border shadow-none rounded-2xl {card_cls} p-4 gap-1.5"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label(badge).classes(
                f"text-[11px] font-semibold uppercase tracking-wider {badge_cls}"
            )
            if dialog is not None:
                ui.button("Reasoning", icon="psychology", on_click=dialog.open).props(
                    "flat dense no-caps size=sm color=slate-6"
                ).classes("rounded-full px-2 text-xs text-slate-500 hover:text-blue-700")
        ui.markdown(msg.get("content", "")).classes("text-sm text-slate-800 leading-relaxed")


def build_analyst_and_chat(
    state: AppState,
    hist_df: pl.DataFrame,
    get_active_context: Callable[[], tuple[SimulationConfig, SimulationResults, dict[str, Any]]],
    on_chat_submit: Callable[[], Any] | None = None,
) -> tuple[Callable[[], Any], Callable[[], None]]:
    """Builds the airy AI Scenario Analyst card and integrated RAM chat conversation.

    Returns:
        Tuple of `(refresh_regime_banner, mount_pinned_footer)` where
        `mount_pinned_footer()` must be called at top-level page scope.
    """
    with ui.card().classes("w-full mest-surface p-6 gap-4 mb-24"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("auto_awesome", size="22px").classes("text-blue-600")
                with ui.column().classes("gap-0"):
                    ui.label("AI Scenario Analyst").classes(
                        "text-lg font-semibold tracking-tight text-slate-900"
                    )
                    ui.label(
                        "Local Ollama narrative, verified Polars What-If / Safe-Spend / Sensitivity tools, and RAM-only chat"
                    ).classes("text-xs text-slate-500")

            run_btn = ui.button("Run AI Scenario Analysis", icon="play_arrow").props(
                "unelevated color=blue-7 no-caps"
            ).classes("rounded-lg font-medium px-4")

        @ui.refreshable
        def _regime_banner() -> None:
            _, _, stats_payload = get_active_context()
            with ui.row().classes(
                "w-full items-center justify-between flex-wrap gap-2 "
                "bg-slate-50 border border-slate-200/80 rounded-xl px-4 py-2.5"
            ):
                ui.markdown(
                    f"**Regime Classification:** {stats_payload['regime_classification']}"
                ).classes("text-xs text-slate-700")
                ui.label(f"Model: {state.selected_model}").classes(
                    "text-[11px] font-semibold text-blue-700 bg-blue-50 border border-blue-200/80 "
                    "px-2.5 py-0.5 rounded-full"
                )

        _regime_banner()

        baseline_box = ui.column().classes("w-full gap-2")

        async def _run_baseline() -> None:
            run_btn.disable()
            baseline_box.clear()
            try:
                config, _, stats_payload = get_active_context()
                ans_text, t_text, r_text = await _stream_into_card(
                    baseline_box,
                    _BASELINE_PROMPT,
                    stats_payload,
                    state.selected_model,
                    base_config=config,
                    historical_df=hist_df,
                )
                state.baseline_analysis = {
                    "content": ans_text,
                    "thought": t_text,
                    "reflection": r_text,
                }
            finally:
                run_btn.enable()

        run_btn.on_click(_run_baseline)

        ui.separator().classes("bg-slate-200/70 my-1")

        ui.label("Conversation").classes(
            "text-xs font-semibold uppercase tracking-widest text-slate-400"
        )

        chat_container = ui.column().classes(
            "w-full bg-slate-50/70 border border-slate-200/70 rounded-2xl p-4 gap-3"
        )
        with chat_container:
            empty_notice = ui.label(
                "Ask a question below about the chart, metrics, or a What-If scenario "
                "(tool-capable models automatically run verified Polars simulations; memory stays strictly in RAM)."
            ).classes("text-xs text-slate-500")

    footer_refs: dict[str, Any] = {}

    async def _send_chat() -> None:
        chat_input = footer_refs["input"]
        send_btn = footer_refs["button"]
        prompt = str(chat_input.value or "").strip()
        if not prompt:
            return
        if on_chat_submit is not None:
            on_chat_submit()
        chat_input.set_value("")
        send_btn.disable()
        empty_notice.set_visibility(False)

        prior_history = state.build_chat_history_for_llm()
        user_msg = {"role": "user", "content": prompt}
        state.messages.append(user_msg)
        with chat_container:
            _render_saved_message(user_msg, model_label=state.selected_model)
            with ui.card().classes(
                "w-full border shadow-none rounded-2xl bg-white border-slate-200/90 mr-8 p-4 gap-1.5"
            ):
                ui.label("MEST Analyst").classes(
                    "text-[11px] font-semibold uppercase tracking-wider text-slate-500"
                )
                stream_col = ui.column().classes("w-full gap-1.5")

        try:
            config, _, stats_payload = get_active_context()
            ans_text, t_text, r_text = await _stream_into_card(
                stream_col,
                prompt,
                stats_payload,
                state.selected_model,
                chat_history=prior_history,
                base_config=config,
                historical_df=hist_df,
            )
            state.messages.append(
                {
                    "role": "assistant",
                    "content": ans_text,
                    "thought": t_text,
                    "reflection": r_text,
                }
            )
        finally:
            send_btn.enable()

    def _mount_pinned_footer() -> None:
        with ui.footer().classes(
            "bg-white/95 backdrop-blur border-t border-slate-200/90 px-6 py-3 shadow-sm"
        ), ui.row().classes("w-full max-w-6xl mx-auto items-center gap-3 no-wrap"):
            footer_refs["input"] = (
                ui.input(placeholder="Ask a question about this scenario...")
                .props("outlined dense rounded bg-color=grey-1")
                .classes("flex-grow")
                .on("keydown.enter", _send_chat)
            )
            footer_refs["button"] = (
                ui.button("Send", icon="arrow_upward", on_click=_send_chat)
                .props("unelevated color=blue-7 no-caps")
                .classes("rounded-full px-5 font-medium")
            )

    return _regime_banner.refresh, _mount_pinned_footer
