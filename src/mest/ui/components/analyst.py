"""Async streaming AI Scenario Analyst & pinned footer Chat Frame for NiceGUI."""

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
    "(the worst, best, and most probable scenarios) and evaluate the vulnerability of the decumulation bridge."
)


def _append_sub_q(existing: str, content: str, *, with_icon: bool) -> str:
    """Appends a sub-question header to an accumulating markdown block."""
    if not existing and not with_icon:
        return ""
    sep = "\n\n---\n\n" if existing else ""
    label = f"**❓ Sub-Question:** {content}\n\n" if with_icon else f"**Sub-Question:** {content}\n\n"
    return f"{existing}{sep}{label}"


@dataclass
class _StreamState:
    """Accumulates live CoT, Self-Reflection, and Response markdown streams."""

    model: str
    thought_md: ui.markdown
    reflection_md: ui.markdown
    response_md: ui.markdown
    thought: str = ""
    reflection: str = ""
    response: str = ""
    reasoning_notice_shown: bool = False

    def apply(self, chunk_type: str, content: str) -> None:
        """Applies one typed stream chunk and pushes live markdown updates."""
        if chunk_type == "thought":
            self.thought += content
            self.thought_md.set_content(self.thought)
            if not self.response and not self.reasoning_notice_shown:
                self.response_md.set_content(
                    f"💭 *`{self.model}` is reasoning - expand **Chain of Thought** above to watch live...*"
                )
                self.reasoning_notice_shown = True
        elif chunk_type == "reflection":
            self.reflection += content
            self.reflection_md.set_content(self.reflection)
        elif chunk_type == "tool_result":
            prefix = "\n\n" if self.response else ""
            self.response += f"{prefix}> 🧮 **{content}**\n\n"
            self.response_md.set_content(self.response)
        elif chunk_type == "response":
            self.response += content
            self.response_md.set_content(self.response)
        elif chunk_type == "sub_question":
            self._append_sub_question(content)

    def _append_sub_question(self, content: str) -> None:
        self.response = _append_sub_q(self.response, content, with_icon=True)
        self.response_md.set_content(self.response)
        self.thought = _append_sub_q(self.thought, content, with_icon=False)
        if self.thought:
            self.thought_md.set_content(self.thought)
        self.reflection = _append_sub_q(self.reflection, content, with_icon=False)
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
    """Asynchronously streams CoT, SR, What-If tool results, and response into a NiceGUI column."""
    with container:
        with ui.expansion("💭 Chain of Thought (CoT)", value=False).classes(
            "w-full bg-slate-900/60 rounded text-xs"
        ):
            thought_md = ui.markdown("").classes("text-xs text-slate-300")
        with ui.expansion("🤔 Self-Reflection (SR)", value=False).classes(
            "w-full bg-slate-900/60 rounded text-xs"
        ):
            reflection_md = ui.markdown("").classes("text-xs text-slate-300")
        response_md = ui.markdown(f"⏳ *Waiting for `{model}`...*").classes(
            "text-sm text-slate-100 w-full mt-2"
        )

    stream = _StreamState(model, thought_md, reflection_md, response_md)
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


def _render_saved_message(msg: dict[str, str]) -> None:
    """Renders one persisted user or assistant message bubble inside the chat container."""
    is_user = msg.get("role") == "user"
    bg = "bg-indigo-950/70 border-indigo-500/30" if is_user else "bg-slate-900/70 border-slate-700/50"
    badge = "🧑 You" if is_user else "🤖 MEST Analyst"
    with ui.card().classes(f"w-full border {bg} p-3 gap-1"):
        ui.label(badge).classes("text-xs font-bold text-slate-400")
        ui.markdown(msg.get("content", "")).classes("text-sm text-slate-100")
        if msg.get("thought"):
            with ui.expansion("💭 Thought process", value=False).classes(
                "w-full bg-slate-950/50 rounded text-xs"
            ):
                ui.markdown(msg["thought"]).classes("text-xs text-slate-300")
        if msg.get("reflection"):
            with ui.expansion("🤔 Self-reflection", value=False).classes(
                "w-full bg-slate-950/50 rounded text-xs"
            ):
                ui.markdown(msg["reflection"]).classes("text-xs text-slate-300")


def build_analyst_and_chat(
    state: AppState,
    hist_df: pl.DataFrame,
    get_active_context: Callable[[], tuple[SimulationConfig, SimulationResults, dict[str, Any]]],
) -> tuple[Callable[[], Any], Callable[[], None]]:
    """Builds the AI Scenario Analyst section and RAM chat log.

    Returns:
        Tuple of `(refresh_regime_banner, mount_pinned_footer)` where
        `mount_pinned_footer()` must be called at top-level page scope.
    """
    ui.separator().classes("my-4 bg-slate-800")
    ui.label("🤖 AI Scenario Analyst").classes("text-xl font-bold text-slate-100")

    @ui.refreshable
    def _regime_banner() -> None:
        _, _, stats_payload = get_active_context()
        with ui.card().classes(
            "w-full bg-indigo-950/50 border border-indigo-500/30 px-4 py-2"
        ):
            ui.markdown(
                f"📋 **Deterministic Regime Classification:** {stats_payload['regime_classification']} "
                f"· **Active Model:** `{state.selected_model}`"
            ).classes("text-sm text-indigo-100")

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

    run_btn = ui.button("🚀 Run AI Scenario Analysis", on_click=_run_baseline).props(
        "color=indigo no-caps"
    )

    ui.separator().classes("my-4 bg-slate-800")
    ui.label("💬 Chat with LLM Analyst").classes("text-xl font-bold text-slate-100")

    chat_container = ui.column().classes(
        "w-full border border-slate-700/60 bg-slate-950/60 rounded-xl p-4 gap-3 mb-20"
    )
    with chat_container:
        empty_notice = ui.label(
            "Ask a question below about the chart, metrics, or a What-If scenario "
            "(tool-capable models automatically run verified Polars simulations; memory stays strictly in RAM)."
        ).classes("text-xs text-slate-400")

    footer_refs: dict[str, Any] = {}

    async def _send_chat() -> None:
        chat_input = footer_refs["input"]
        send_btn = footer_refs["button"]
        prompt = str(chat_input.value or "").strip()
        if not prompt:
            return
        chat_input.set_value("")
        send_btn.disable()
        empty_notice.set_visibility(False)

        prior_history = state.build_chat_history_for_llm()
        user_msg = {"role": "user", "content": prompt}
        state.messages.append(user_msg)
        with chat_container:
            _render_saved_message(user_msg)
            with ui.card().classes(
                "w-full border bg-slate-900/70 border-slate-700/50 p-3 gap-1"
            ):
                ui.label("🤖 MEST Analyst").classes("text-xs font-bold text-slate-400")
                stream_col = ui.column().classes("w-full gap-1")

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
            "bg-slate-950/95 border-t border-slate-800 px-6 py-3"
        ), ui.row().classes("w-full max-w-7xl mx-auto items-center gap-3"):
            footer_refs["input"] = (
                ui.input(placeholder="Ask a question about this scenario...")
                .props("outlined dense dark rounded")
                .classes("flex-grow")
                .on("keydown.enter", _send_chat)
            )
            footer_refs["button"] = ui.button("Send", on_click=_send_chat).props(
                "color=indigo no-caps"
            )

    return _regime_banner.refresh, _mount_pinned_footer
