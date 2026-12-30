"""Orchestrator for local Ollama LLM integration.

This module implements the cognitive architecture reasoning loop, including:
1. Decomposed query parsing (for queries > 50 tokens).
2. Chain of Thought (CoT) system prompt injection.
3. Self-Reflection (SR) verification.
4. Asynchronous streaming of structured chunks (thoughts, reflections, responses).
"""

from collections.abc import Generator, Iterator
import json
import os
import re
from typing import Any

from loguru import logger
import requests

OLLAMA_BASE_URL = os.getenv("MEST_OLLAMA_URL", "http://localhost:11434")

_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")

_TAG_TRANSITIONS: dict[str, str] = {
    "<thought>": "thought",
    "</thought>": "response",
    "<reflection>": "reflection",
    "</reflection>": "response",
    "<response>": "response",
    "</response>": "response",
}
_SAFE_TAIL_LEN = max(len(tag) for tag in _TAG_TRANSITIONS) - 1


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


def _format_chat_history(chat_history: list[dict[str, str]] | None) -> str:
    """Formats recent RAM-only conversation history into a prompt section."""
    if not chat_history:
        return ""
    lines: list[str] = []
    for msg in chat_history[-10:]:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    if not lines:
        return ""
    return "Conversation History:\n" + "\n".join(lines) + "\n\n"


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


def stream_cot_sr(
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    chat_history: list[dict[str, str]] | None = None,
) -> Generator[dict[str, str], None, None]:
    """Sends prompt and stats to Ollama and yields parsed thought/reflection/response tokens.

    Args:
        prompt: The specific sub-question or user query.
        stats: Dictionary of simulation result metrics.
        model: Local Ollama model name.
        chat_history: Optional prior conversation turns (RAM-only session context).

    Yields:
        Structured chunks with "type" and "content".
    """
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
    )

    history_block = _format_chat_history(chat_history)
    user_prompt = (
        f"Simulation Stats:\n{json.dumps(stats, indent=2)}\n\n"
        f"{history_block}"
        f"User Question: {prompt}"
    )

    payload = {
        "model": model,
        "prompt": f"{system_prompt}\n\n{user_prompt}",
        "stream": True,
    }

    parser = _XmlStreamParser()
    try:
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/generate", json=payload, stream=True, timeout=180
        ) as response:
            response.raise_for_status()
            try:
                for chunk in _iter_ollama_chunks(response):
                    native_thinking = chunk.get("thinking", "")
                    if native_thinking:
                        yield {"type": "thought", "content": str(native_thinking)}
                    resp_token = chunk.get("response", "")
                    if resp_token:
                        yield from parser.feed(str(resp_token))
            except requests.RequestException as stream_err:
                logger.error("Ollama stream interrupted mid-response: {}", stream_err)
                yield from parser.flush()
                yield {
                    "type": "response",
                    "content": f"\n\n[Stream interrupted due to Ollama connection error: {stream_err}]",
                }
                return
            yield from parser.flush()
    except requests.RequestException as err:
        logger.error("Failed to connect to local Ollama instance: {}", err)
        yield {"type": "response", "content": f"Failed to connect to local Ollama instance: {err}"}


def generate_analysis_stream(
    prompt: str,
    stats: dict[str, Any],
    model: str = "llama3",
    chat_history: list[dict[str, str]] | None = None,
) -> Generator[dict[str, str], None, None]:
    """Main orchestrator entry point. Streams analysis for both short and long queries.

    Args:
        prompt: The user query string.
        stats: Dictionary of simulation result metrics.
        model: Local Ollama model name.
        chat_history: Optional prior conversation turns (RAM-only session context).

    Yields:
        Structured chunks containing type (sub_question, thought, reflection, response)
        and content.
    """
    tokens = prompt.split()
    if len(tokens) > 50:
        sub_questions = decompose_query(prompt, model=model)
        for sq in sub_questions:
            yield {"type": "sub_question", "content": sq}
            yield from stream_cot_sr(sq, stats, model=model, chat_history=chat_history)
    else:
        yield from stream_cot_sr(prompt, stats, model=model, chat_history=chat_history)
