"""Orchestrator for local Ollama LLM integration.

This module implements the cognitive architecture reasoning loop, including:
1. Decomposed query parsing (for queries > 50 words).
2. Structured `/api/chat` multi-turn messaging with CoT & Self-Reflection.
3. Local Polars `simulate_what_if` tool calling with graceful non-tool fallback.
4. Chunk-invariant XML & native Ollama `"thinking"` streaming.
"""

import asyncio
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
import json
import os
import re
import time
from typing import Any

import httpx
from loguru import logger
import polars as pl
import requests

from mest.core.diagnostics import run_sensitivity_scan
from mest.core.simulator import SimulationConfig, run_simulation
from mest.core.solver import solve_safe_monthly_withdrawal

OLLAMA_BASE_URL = os.getenv("MEST_OLLAMA_URL", "http://localhost:11434")

_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")

_EMBEDDING_MODEL_MARKERS = (
    "embed",
    "bge-",
    "e5-",
    "gte-",
    "all-minilm",
)

_TAG_TRANSITIONS: dict[str, str] = {
    "<thought>": "thought",
    "</thought>": "response",
    "<reflection>": "reflection",
    "</reflection>": "response",
    "<response>": "response",
    "</response>": "response",
}
_SAFE_TAIL_LEN = max(len(tag) for tag in _TAG_TRANSITIONS) - 1

_INT_OVERRIDE_FIELDS = {
    "simulation_duration_months",
    "bootstrap_block_size_months",
}
_FLOAT_OVERRIDE_FIELDS = {
    "starting_principal",
    "monthly_withdrawal",
    "mean_return_annual",
    "volatility_annual",
    "inflation_annual",
    "equity_weight",
    "guardrail_drawdown_threshold",
    "guardrail_withdrawal_cut",
    "annual_fee_rate",
}

WHAT_IF_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "simulate_what_if",
        "description": (
            "Runs a verified local Polars decumulation simulation with modified scenario "
            "parameters and returns exact metrics and deltas vs. the current baseline."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "starting_principal": {"type": "number", "description": "Starting balance in dollars"},
                "monthly_withdrawal": {
                    "type": "number",
                    "description": "Baseline real monthly spending ($)",
                },
                "simulation_duration_months": {
                    "type": "integer",
                    "description": "Total horizon in months (60-360)",
                },
                "mean_return_annual": {
                    "type": "number",
                    "description": "Expected annual nominal return as decimal (e.g. 0.07)",
                },
                "volatility_annual": {
                    "type": "number",
                    "description": "Annual volatility as decimal (e.g. 0.12)",
                },
                "inflation_annual": {
                    "type": "number",
                    "description": "Expected annual inflation as decimal (e.g. 0.03)",
                },
                "equity_weight": {
                    "type": "number",
                    "description": "S&P 500 allocation weight in [0.0, 1.0]",
                },
                "bootstrap_block_size_months": {
                    "type": "integer",
                    "description": "Bootstrap block length in months (1-60)",
                },
                "annual_fee_rate": {
                    "type": "number",
                    "description": "Annual portfolio fee / expense ratio as decimal (e.g. 0.005 for 0.5%)",
                },
            },
        },
    },
}

SOLVE_SAFE_SPEND_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "solve_safe_monthly_withdrawal",
        "description": (
            "Runs a verified binary-search Polars solver to find the highest sustainable "
            "baseline real monthly spending meeting a target success probability."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_success_probability": {
                    "type": "number",
                    "description": "Target survival fraction in (0.0, 1.0], e.g. 0.90 for 90%",
                },
            },
        },
    },
}

SENSITIVITY_SCAN_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_sensitivity_scan",
        "description": (
            "Runs a verified Polars Tornado sensitivity scan across spending, principal, "
            "fees, horizon, and macro/equity assumptions, ranking the largest risk drivers."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}

ALL_POLARS_TOOLS: list[dict[str, Any]] = [
    WHAT_IF_TOOL_SCHEMA,
    SOLVE_SAFE_SPEND_TOOL_SCHEMA,
    SENSITIVITY_SCAN_TOOL_SCHEMA,
]


def filter_chat_models(models: list[str]) -> list[str]:
    """Filters out embedding-only models when chat-capable models are available.

    Args:
        models: Raw list of Ollama model names from `/api/tags`.

    Returns:
        Filtered list of chat-capable models, or the original list if all models
        match embedding markers.
    """
    chat_models = [
        m
        for m in models
        if not any(marker in m.lower() for marker in _EMBEDDING_MODEL_MARKERS)
    ]
    return chat_models if chat_models else list(models)


def run_what_if_simulation(
    base_config: SimulationConfig,
    overrides: dict[str, Any],
    historical_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Executes a whitelisted local Polars What-If simulation against the baseline config.

    Args:
        base_config: Current active SimulationConfig.
        overrides: Candidate parameter overrides requested by the LLM or user.
        historical_df: Historical regimes DataFrame (required for historical modes).

    Returns:
        Dictionary of baseline metrics, what-if metrics, and exact deltas,
        or an `{"error": ...}` dictionary if overrides are invalid.
    """
    sanitized: dict[str, Any] = {}
    try:
        for key, raw_val in overrides.items():
            if key in _INT_OVERRIDE_FIELDS:
                sanitized[key] = int(raw_val)
            elif key in _FLOAT_OVERRIDE_FIELDS:
                sanitized[key] = float(raw_val)
        what_if_config = replace(base_config, **sanitized)
        base_res = run_simulation(base_config, historical_df=historical_df)
        new_res = run_simulation(what_if_config, historical_df=historical_df)
    except (ValueError, TypeError) as err:
        return {"error": f"Invalid what-if parameters: {err}", "overrides": sanitized}

    return {
        "overrides_applied": sanitized,
        "baseline_success_probability": round(base_res.success_probability, 6),
        "what_if_success_probability": round(new_res.success_probability, 6),
        "delta_success_probability": round(
            new_res.success_probability - base_res.success_probability, 6
        ),
        "baseline_median_ending_balance": round(base_res.median_ending_balance, 2),
        "what_if_median_ending_balance": round(new_res.median_ending_balance, 2),
        "delta_median_ending_balance": round(
            new_res.median_ending_balance - base_res.median_ending_balance, 2
        ),
        "baseline_p10_ending_balance": round(base_res.percentile_10th_ending_balance, 2),
        "what_if_p10_ending_balance": round(new_res.percentile_10th_ending_balance, 2),
        "delta_p10_ending_balance": round(
            new_res.percentile_10th_ending_balance - base_res.percentile_10th_ending_balance, 2
        ),
        "what_if_average_failure_month": round(new_res.average_failure_month, 2),
    }


def _run_solver_tool(
    base_config: SimulationConfig,
    args: dict[str, Any],
    historical_df: pl.DataFrame | None,
) -> tuple[dict[str, Any], str]:
    """Executes the local Polars safe-spending binary solver tool."""
    try:
        raw_target = float(args.get("target_success_probability", 0.90))
        target = raw_target / 100.0 if 1.0 < raw_target <= 100.0 else raw_target
        res = solve_safe_monthly_withdrawal(
            base_config, target_success=target, historical_df=historical_df
        )
    except (ValueError, TypeError) as err:
        err_dict: dict[str, Any] = {"error": f"Safe-spend solver rejected: {err}"}
        return err_dict, f"Safe-Spend Solver rejected: {err}"

    delta_w = res.max_monthly_withdrawal - base_config.monthly_withdrawal
    payload: dict[str, Any] = {
        "feasible": res.feasible,
        "target_success_probability": round(res.target_success_probability, 4),
        "achieved_success_probability": round(res.achieved_success_probability, 4),
        "max_monthly_withdrawal": round(res.max_monthly_withdrawal, 2),
        "delta_vs_current_monthly_withdrawal": round(delta_w, 2),
    }
    if res.feasible:
        summary = (
            f"Verified Polars Safe-Spend Solver (target >= {res.target_success_probability * 100:.0f}%): "
            f"Max Safe Spend **${res.max_monthly_withdrawal:,.0f}/mo** ({delta_w:+,.0f}/mo vs. current) · "
            f"Achieved **{res.achieved_success_probability * 100:.1f}%**"
        )
    else:
        summary = (
            f"Verified Polars Safe-Spend Solver: Target >= {res.target_success_probability * 100:.0f}% "
            f"not feasible even at $0/mo base spend (achieves {res.achieved_success_probability * 100:.1f}%)"
        )
    return payload, summary


def _run_sensitivity_tool(
    base_config: SimulationConfig,
    historical_df: pl.DataFrame | None,
) -> tuple[dict[str, Any], str]:
    """Executes the local Polars Tornado sensitivity scanner tool."""
    scan = run_sensitivity_scan(base_config, historical_df=historical_df)
    top_bars = scan.bars[:3]
    payload: dict[str, Any] = {
        "baseline_success_probability": round(scan.baseline_success_probability, 4),
        "ranked_levers": [
            {
                "lever": b.lever,
                "impact_spread_pp": b.impact_spread_pp,
                "low_label": b.low_label,
                "delta_low_pp": b.delta_low_pp,
                "high_label": b.high_label,
                "delta_high_pp": b.delta_high_pp,
            }
            for b in scan.bars
        ],
    }
    top_str = "; ".join(f"{b.lever} ({b.impact_spread_pp:.1f} pp swing)" for b in top_bars)
    summary = f"Verified Polars Sensitivity Scan — Top Risk Levers: {top_str}"
    return payload, summary


def _format_tool_result_markdown(tool_result: dict[str, Any]) -> str:
    """Formats a verified Polars What-If result dictionary for UI display."""
    if "error" in tool_result:
        return f"What-If check rejected: {tool_result['error']}"
    overrides = tool_result.get("overrides_applied", {})
    override_str = ", ".join(f"`{k}={v}`" for k, v in overrides.items()) or "none"
    delta_prob = float(tool_result["delta_success_probability"]) * 100.0
    delta_med = float(tool_result["delta_median_ending_balance"])
    new_prob = float(tool_result["what_if_success_probability"]) * 100.0
    new_med = float(tool_result["what_if_median_ending_balance"])
    return (
        f"Verified Polars What-If ({override_str}): "
        f"Success **{new_prob:.1f}%** ({delta_prob:+.1f} pp) · "
        f"Median **${new_med:,.0f}** ({delta_med:+,.0f})"
    )


def decompose_query(query: str, model: str = "llama3") -> list[str]:
    """Decomposes a complex query into a list of individual sub-questions.

    Args:
        query: The user query string.
        model: The local Ollama model to use.

    Returns:
        A list of sub-questions.
    """
    decomp_prompt = (
        "You are a financial analysis assistant. Decompose the following complex retirement query "
        "into a clean list of individual, specific, actionable sub-questions that need to be answered. "
        "Provide ONLY the numbered list of sub-questions, nothing else. "
        "Do not write any introductory or concluding text.\n\n"
        f"Query: {query}"
    )

    payload = {
        "model": model,
        "prompt": decomp_prompt,
        "stream": False,
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=180
        )
        response.raise_for_status()
        data = response.json()
        response_text = str(data.get("response", ""))
    except (requests.RequestException, ValueError) as err:
        logger.warning("Ollama query decomposition failed; falling back to original query: {}", err)
        return [query]

    sub_questions: list[str] = []
    for raw_line in response_text.splitlines():
        match = _LIST_ITEM_RE.match(raw_line)
        if match:
            cleaned = match.group(1).strip()
            if cleaned:
                sub_questions.append(cleaned)

    return sub_questions if sub_questions else [query]


class _XmlStreamParser:
    """Incremental, chunk-invariant XML tag parser for <thought>/<reflection>/<response>."""

    def __init__(self) -> None:
        self._state = "response"
        self._buffer = ""

    def feed(self, token: str) -> Generator[dict[str, str], None, None]:
        """Feeds one token chunk and yields any safely parsed typed chunks."""
        self._buffer += token

        while True:
            earliest_idx = -1
            earliest_tag = ""
            for tag in _TAG_TRANSITIONS:
                idx = self._buffer.find(tag)
                if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                    earliest_idx = idx
                    earliest_tag = tag

            if earliest_idx == -1:
                break

            if earliest_idx > 0:
                yield {"type": self._state, "content": self._buffer[:earliest_idx]}
            self._state = _TAG_TRANSITIONS[earliest_tag]
            self._buffer = self._buffer[earliest_idx + len(earliest_tag) :]

        if len(self._buffer) > _SAFE_TAIL_LEN:
            yield {"type": self._state, "content": self._buffer[:-_SAFE_TAIL_LEN]}
            self._buffer = self._buffer[-_SAFE_TAIL_LEN:]

    def flush(self) -> Generator[dict[str, str], None, None]:
        """Flushes any remaining buffered text at end-of-stream."""
        if self._buffer:
            yield {"type": self._state, "content": self._buffer}
            self._buffer = ""


def parse_tokens(response_stream: Iterator[str]) -> Generator[dict[str, str], None, None]:
    """Parses a stream of text tokens and yields structured chunks based on XML tags.

    Uses an earliest-tag scanning loop so output is invariant to arbitrary
    chunk boundaries and never leaks XML tags when multiple tags arrive together.

    Args:
        response_stream: An iterator yielding text tokens as they stream from Ollama.

    Yields:
        Dictionaries containing "type" (thought, reflection, or response) and
        "content" (token chunk).
    """
    parser = _XmlStreamParser()
    for token in response_stream:
        yield from parser.feed(token)
    yield from parser.flush()


def _iter_ollama_chunks(
    response: requests.Response,
) -> Generator[dict[str, Any], None, None]:
    """Decodes NDJSON lines from an Ollama streaming response, logging malformed lines."""
    for line in response.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as parse_err:
            logger.warning("Skipping malformed Ollama stream chunk: {}", parse_err)
            continue
        if isinstance(chunk, dict):
            yield chunk


def _extract_stream_deltas(chunk: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    """Extracts (thinking, content, tool_calls) from either /api/chat or /api/generate JSON."""
    msg = chunk.get("message")
    if isinstance(msg, dict):
        thinking = str(msg.get("thinking", "") or "")
        content = str(msg.get("content", "") or "")
        raw_tools = msg.get("tool_calls")
        tool_calls = [tc for tc in raw_tools if isinstance(tc, dict)] if isinstance(raw_tools, list) else []
        return thinking, content, tool_calls
    thinking = str(chunk.get("thinking", "") or "")
    content = str(chunk.get("response", "") or "")
    return thinking, content, []


def _build_chat_messages(
    prompt: str,
    stats: dict[str, Any],
    chat_history: list[dict[str, str]] | None,
    has_tool: bool,
) -> list[dict[str, Any]]:
    """Constructs structured Ollama `/api/chat` messages with system instructions and history."""
    tool_instruction = (
        "\nYou have three verified local Polars tools available:\n"
        "- `simulate_what_if`: call for 'what-if' questions with changed parameters (spending, principal, "
        "return, inflation, volatility, equity allocation, or fee).\n"
        "- `solve_safe_monthly_withdrawal`: call when asked for the maximum safe monthly spending "
        "to reach a target survival rate (e.g., 90% or 95%).\n"
        "- `run_sensitivity_scan`: call when asked which assumptions or risk levers most affect the plan.\n"
        "Always call the appropriate tool first so your answer cites exact Polars results."
        if has_tool
        else ""
    )
    system_prompt = (
        "You are an expert economic and financial analysis assistant for MEST (Macro-Economic Scenario Tester). "
        "Analyze the user's decumulation strategy based on the simulation statistics.\n\n"
        "You MUST format your analysis exactly using XML tags in the following sequence:\n"
        "1. Open a `<thought>` block and output your step-by-step mathematical, economic, and logical deductions.\n"
        "2. Close the `</thought>` block.\n"
        "3. Open a `<reflection>` block and review your deductions for any arithmetic errors, economic fallacies, "
        "or contradictions, making corrections if needed.\n"
        "4. Close the `</reflection>` block.\n"
        "5. Open a `<response>` block and write your plain-English translation and final summary of findings.\n"
        "6. Close the `</response>` block.\n\n"
        "Example format:\n"
        "<thought>Step-by-step thinking...</thought>\n"
        "<reflection>Review and correction...</reflection>\n"
        "<response>Final plain-English findings...</response>"
        f"{tool_instruction}"
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if chat_history:
        for turn in chat_history[-10:]:
            role = turn.get("role", "user")
            content = turn.get("content", "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    user_content = f"Simulation Stats:\n{json.dumps(stats, indent=2)}\n\nUser Question: {prompt}"
    messages.append({"role": "user", "content": user_content})
    return messages


def _consume_chat_response(
    response: requests.Response,
    collected_tool_calls: list[dict[str, Any]],
) -> Generator[dict[str, str], None, None]:
    """Consumes an open Ollama `/api/chat` streaming response into typed chunks."""
    parser = _XmlStreamParser()
    try:
        for chunk in _iter_ollama_chunks(response):
            native_thinking, resp_token, tool_calls = _extract_stream_deltas(chunk)
            if tool_calls:
                collected_tool_calls.extend(tool_calls)
            if native_thinking:
                yield {"type": "thought", "content": native_thinking}
            if resp_token:
                yield from parser.feed(resp_token)
    except requests.RequestException as stream_err:
        logger.error("Ollama stream interrupted mid-response: {}", stream_err)
        yield from parser.flush()
        yield {
            "type": "response",
            "content": f"\n\n[Stream interrupted due to Ollama connection error: {stream_err}]",
        }
        return

    yield from parser.flush()


def _post_and_stream_chat(
    messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]] | None,
    collected_tool_calls: list[dict[str, Any]],
) -> Generator[dict[str, str], None, None]:
    """Posts to Ollama `/api/chat`, streams parsed chunks, and records any tool_calls."""
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if tools:
        payload["tools"] = tools

    with requests.post(
        f"{OLLAMA_BASE_URL}/api/chat", json=payload, stream=True, timeout=180
    ) as response:
        response.raise_for_status()
        yield from _consume_chat_response(response, collected_tool_calls)


def _execute_tool_calls(
    tool_calls: list[dict[str, Any]],
    base_config: SimulationConfig,
    historical_df: pl.DataFrame | None,
) -> list[tuple[dict[str, Any], str]]:
    """Runs requested local Polars tools and returns `(result_dict, markdown)` pairs."""
    executed: list[tuple[dict[str, Any], str]] = []
    for call in tool_calls:
        fn = call.get("function")
        if not isinstance(fn, dict):
            continue
        fn_name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {}
        args = raw_args if isinstance(raw_args, dict) else {}

        if fn_name == "simulate_what_if":
            result = run_what_if_simulation(base_config, args, historical_df=historical_df)
            executed.append((result, _format_tool_result_markdown(result)))
        elif fn_name == "solve_safe_monthly_withdrawal":
            executed.append(_run_solver_tool(base_config, args, historical_df))
        elif fn_name == "run_sensitivity_scan":
            executed.append(_run_sensitivity_tool(base_config, historical_df))
    return executed


def _stream_with_tool_fallback(
    messages: list[dict[str, Any]],
    fallback_messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]] | None,
    pending_tool_calls: list[dict[str, Any]],
) -> Generator[dict[str, str], None, None]:
    """Streams `/api/chat`, automatically retrying without tools on HTTP 400."""
    try:
        yield from _post_and_stream_chat(
            messages, model=model, tools=tools, collected_tool_calls=pending_tool_calls
        )
    except requests.HTTPError as http_err:
        status = http_err.response.status_code if http_err.response is not None else None
        if tools is not None and status == 400:
            logger.info(
                "Model '{}' does not support Ollama tool calling; retrying without tools.", model
            )
            yield from _post_and_stream_chat(
                fallback_messages, model=model, tools=None, collected_tool_calls=[]
            )
            return
        raise


def stream_cot_sr(  # noqa: PLR0913
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
) -> Generator[dict[str, str], None, None]:
    """Sends structured chat messages to Ollama and yields parsed stream chunks.

    When `base_config` is supplied, exposes the local `simulate_what_if` Polars tool
    and transparently falls back if the chosen model does not support tool calling.

    Args:
        prompt: The specific sub-question or user query.
        stats: Dictionary of simulation result metrics.
        model: Local Ollama model name.
        chat_history: Optional prior conversation turns (RAM-only session context).
        base_config: Optional active SimulationConfig enabling local What-If tool calls.
        historical_df: Optional historical regimes DataFrame for What-If tool runs.

    Yields:
        Structured chunks with "type" (thought, reflection, response, tool_result)
        and "content".
    """
    tools = ALL_POLARS_TOOLS if base_config is not None else None
    messages = _build_chat_messages(prompt, stats, chat_history, has_tool=tools is not None)
    fallback_messages = _build_chat_messages(prompt, stats, chat_history, has_tool=False)
    pending_tool_calls: list[dict[str, Any]] = []

    try:
        yield from _stream_with_tool_fallback(
            messages, fallback_messages, model, tools, pending_tool_calls
        )
        if pending_tool_calls and base_config is not None:
            executed = _execute_tool_calls(pending_tool_calls, base_config, historical_df)
            if executed:
                messages.append(
                    {"role": "assistant", "content": "", "tool_calls": pending_tool_calls}
                )
                for result_dict, summary_md in executed:
                    yield {"type": "tool_result", "content": summary_md}
                    messages.append({"role": "tool", "content": json.dumps(result_dict)})
                yield from _post_and_stream_chat(
                    messages, model=model, tools=None, collected_tool_calls=[]
                )
    except requests.RequestException as err:
        logger.error("Failed to connect to local Ollama instance: {}", err)
        yield {"type": "response", "content": f"Failed to connect to local Ollama instance: {err}"}


def generate_analysis_stream(  # noqa: PLR0913
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
) -> Generator[dict[str, str], None, None]:
    """Main orchestrator entry point. Streams analysis for both short and long queries.

    Args:
        prompt: The user query string.
        stats: Dictionary of simulation result metrics.
        model: Local Ollama model name.
        chat_history: Optional prior conversation turns (RAM-only session context).
        base_config: Optional active SimulationConfig enabling local What-If tool calls.
        historical_df: Optional historical regimes DataFrame for What-If tool runs.

    Yields:
        Structured chunks containing type (sub_question, tool_result, thought,
        reflection, response) and content.
    """
    tokens = prompt.split()
    if len(tokens) > 50:
        sub_questions = decompose_query(prompt, model=model)
        for sq in sub_questions:
            yield {"type": "sub_question", "content": sq}
            yield from stream_cot_sr(
                sq,
                stats,
                model=model,
                chat_history=chat_history,
                base_config=base_config,
                historical_df=historical_df,
            )
    else:
        yield from stream_cot_sr(
            prompt,
            stats,
            model=model,
            chat_history=chat_history,
            base_config=base_config,
            historical_df=historical_df,
        )


# ==========================================
# NATIVE ASYNC OLLAMA CLIENT (httpx)
# ==========================================
_MODEL_CACHE: dict[str, Any] = {"models": [], "expires_at": 0.0}


def clear_ollama_model_cache() -> None:
    """Clears the TTL cache for local Ollama model discovery."""
    _MODEL_CACHE["models"] = []
    _MODEL_CACHE["expires_at"] = 0.0


@asynccontextmanager
async def _resolve_async_client(
    client: httpx.AsyncClient | None, timeout: float
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Yields a provided AsyncClient or creates and cleanly closes a scoped one."""
    if client is not None:
        yield client
        return
    async with httpx.AsyncClient(timeout=timeout) as managed_client:
        yield managed_client


async def afetch_ollama_models(
    ttl_seconds: float = 30.0,
    *,
    force_refresh: bool = False,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Asynchronously fetches and filters chat-capable models from local Ollama.

    Non-empty model lists are cached for `ttl_seconds`; offline failures are
    never cached so starting Ollama takes effect immediately on refresh.
    """
    now = time.monotonic()
    cached_models: list[str] = _MODEL_CACHE["models"]
    if not force_refresh and cached_models and now < float(_MODEL_CACHE["expires_at"]):
        return list(cached_models)

    try:
        async with _resolve_async_client(client, timeout=2.0) as http:
            response = await http.get(f"{OLLAMA_BASE_URL}/api/tags")
            if response.status_code == 200:
                data = response.json()
                raw_models = [str(m["name"]) for m in data.get("models", []) if "name" in m]
                filtered = filter_chat_models(raw_models)
                if filtered:
                    _MODEL_CACHE["models"] = filtered
                    _MODEL_CACHE["expires_at"] = now + ttl_seconds
                return filtered
    except (httpx.HTTPError, ValueError, KeyError) as err:
        logger.warning("Could not fetch local Ollama models asynchronously: {}", err)
    return []


async def adecompose_query(
    query: str,
    model: str = "llama3",
    *,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Asynchronously decomposes a complex query into sub-questions via Ollama."""
    decomp_prompt = (
        "You are a financial analysis assistant. Decompose the following complex retirement query "
        "into a clean list of individual, specific, actionable sub-questions that need to be answered. "
        "Provide ONLY the numbered list of sub-questions, nothing else. "
        "Do not write any introductory or concluding text.\n\n"
        f"Query: {query}"
    )
    payload = {"model": model, "prompt": decomp_prompt, "stream": False}
    try:
        async with _resolve_async_client(client, timeout=180.0) as http:
            response = await http.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
            response_text = str(data.get("response", ""))
    except (httpx.HTTPError, ValueError) as err:
        logger.warning("Async Ollama query decomposition failed; using original query: {}", err)
        return [query]

    sub_questions: list[str] = []
    for raw_line in response_text.splitlines():
        match = _LIST_ITEM_RE.match(raw_line)
        if match:
            cleaned = match.group(1).strip()
            if cleaned:
                sub_questions.append(cleaned)
    return sub_questions if sub_questions else [query]


async def _aiter_ollama_chunks(
    response: httpx.Response,
) -> AsyncGenerator[dict[str, Any], None]:
    """Asynchronously decodes NDJSON lines from an Ollama streaming response."""
    async for line in response.aiter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as parse_err:
            logger.warning("Skipping malformed async Ollama stream chunk: {}", parse_err)
            continue
        if isinstance(chunk, dict):
            yield chunk


async def _aconsume_chat_response(
    response: httpx.Response,
    collected_tool_calls: list[dict[str, Any]],
) -> AsyncGenerator[dict[str, str], None]:
    """Asynchronously consumes NDJSON lines from an open httpx streaming response."""
    parser = _XmlStreamParser()
    try:
        async for chunk in _aiter_ollama_chunks(response):
            native_thinking, resp_token, tool_calls = _extract_stream_deltas(chunk)
            if tool_calls:
                collected_tool_calls.extend(tool_calls)
            if native_thinking:
                yield {"type": "thought", "content": native_thinking}
            if resp_token:
                for parsed in parser.feed(resp_token):
                    yield parsed
    except httpx.HTTPError as stream_err:
        logger.error("Async Ollama stream interrupted mid-response: {}", stream_err)
        for flushed in parser.flush():
            yield flushed
        yield {
            "type": "response",
            "content": f"\n\n[Stream interrupted due to Ollama connection error: {stream_err}]",
        }
        return

    for flushed in parser.flush():
        yield flushed


async def _apost_and_stream_chat(
    http: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]] | None,
    collected_tool_calls: list[dict[str, Any]],
) -> AsyncGenerator[dict[str, str], None]:
    """Posts to Ollama `/api/chat` asynchronously and yields parsed chunks."""
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if tools:
        payload["tools"] = tools

    async with http.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as response:
        response.raise_for_status()
        async for chunk in _aconsume_chat_response(response, collected_tool_calls):
            yield chunk


async def _astream_with_tool_fallback(  # noqa: PLR0913
    http: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    fallback_messages: list[dict[str, Any]],
    *,
    model: str,
    tools: list[dict[str, Any]] | None,
    pending_tool_calls: list[dict[str, Any]],
) -> AsyncGenerator[dict[str, str], None]:
    """Streams `/api/chat` asynchronously, retrying without tools on HTTP 400."""
    try:
        async for item in _apost_and_stream_chat(http, messages, model, tools, pending_tool_calls):
            yield item
    except httpx.HTTPStatusError as http_err:
        if tools is not None and http_err.response.status_code == 400:
            logger.info(
                "Model '{}' does not support Ollama tool calling; retrying async without tools.",
                model,
            )
            async for item in _apost_and_stream_chat(http, fallback_messages, model, None, []):
                yield item
            return
        raise


async def astream_cot_sr(  # noqa: PLR0913
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
    client: httpx.AsyncClient | None = None,
) -> AsyncGenerator[dict[str, str], None]:
    """Asynchronously streams CoT/SR/What-If/Response chunks via httpx `/api/chat`."""
    tools = ALL_POLARS_TOOLS if base_config is not None else None
    messages = _build_chat_messages(prompt, stats, chat_history, has_tool=tools is not None)
    fallback_messages = _build_chat_messages(prompt, stats, chat_history, has_tool=False)
    pending_tool_calls: list[dict[str, Any]] = []

    try:
        async with _resolve_async_client(client, timeout=180.0) as http:
            async for item in _astream_with_tool_fallback(
                http,
                messages,
                fallback_messages,
                model=model,
                tools=tools,
                pending_tool_calls=pending_tool_calls,
            ):
                yield item

            if pending_tool_calls and base_config is not None:
                executed = await asyncio.to_thread(
                    _execute_tool_calls, pending_tool_calls, base_config, historical_df
                )
                if executed:
                    messages.append(
                        {"role": "assistant", "content": "", "tool_calls": pending_tool_calls}
                    )
                    for result_dict, summary_md in executed:
                        yield {"type": "tool_result", "content": summary_md}
                        messages.append({"role": "tool", "content": json.dumps(result_dict)})
                    async for item in _apost_and_stream_chat(http, messages, model, None, []):
                        yield item
    except httpx.HTTPError as err:
        logger.error("Failed to connect to local Ollama instance asynchronously: {}", err)
        yield {"type": "response", "content": f"Failed to connect to local Ollama instance: {err}"}


async def astream_analysis(  # noqa: PLR0913
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    *,
    chat_history: list[dict[str, str]] | None = None,
    base_config: SimulationConfig | None = None,
    historical_df: pl.DataFrame | None = None,
    client: httpx.AsyncClient | None = None,
) -> AsyncGenerator[dict[str, str], None]:
    """Async orchestrator entrypoint streaming analysis without blocking the event loop."""
    if len(prompt.split()) > 50:
        sub_questions = await adecompose_query(prompt, model=model, client=client)
        for sq in sub_questions:
            yield {"type": "sub_question", "content": sq}
            async for item in astream_cot_sr(
                sq,
                stats,
                model=model,
                chat_history=chat_history,
                base_config=base_config,
                historical_df=historical_df,
                client=client,
            ):
                yield item
    else:
        async for item in astream_cot_sr(
            prompt,
            stats,
            model=model,
            chat_history=chat_history,
            base_config=base_config,
            historical_df=historical_df,
            client=client,
        ):
            yield item
