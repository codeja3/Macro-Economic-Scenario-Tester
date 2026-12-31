"""Unit tests for the orchestration and LLM layer of MEST."""

from collections.abc import Generator
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
import requests

from mest.core.simulator import SimulationConfig
from mest.llm.classifier import classify_scenario
from mest.llm.orchestrator import (
    afetch_ollama_models,
    astream_analysis,
    clear_ollama_model_cache,
    decompose_query,
    filter_chat_models,
    generate_analysis_stream,
    parse_tokens,
    run_what_if_simulation,
)


def test_classify_scenario_stagflation() -> None:
    """Verifies return < 4% and inflation > 4% yields Stagflation."""
    assert classify_scenario(mean_return=0.03, volatility=0.12, inflation=0.05) == "Stagflation"
    # Border check: exactly 0.039 and 0.041
    assert classify_scenario(mean_return=0.039, volatility=0.10, inflation=0.041) == "Stagflation"


def test_classify_scenario_disinflationary_growth() -> None:
    """Verifies return > 10% and inflation < 2% yields Disinflationary Growth."""
    assert classify_scenario(mean_return=0.12, volatility=0.15, inflation=0.01) == "Disinflationary Growth"
    # Border check: exactly 0.101 and 0.019
    assert classify_scenario(mean_return=0.101, volatility=0.10, inflation=0.019) == "Disinflationary Growth"


def test_classify_scenario_high_volatility_stress() -> None:
    """Verifies volatility > 20% yields High Volatility Stress Scenario."""
    assert classify_scenario(mean_return=0.05, volatility=0.25, inflation=0.03) == "High Volatility Stress Scenario"
    # Border check
    assert classify_scenario(mean_return=0.08, volatility=0.21, inflation=0.035) == "High Volatility Stress Scenario"


def test_classify_scenario_severe_market_downturn() -> None:
    """Verifies return < 0% yields Severe Market Downturn."""
    assert classify_scenario(mean_return=-0.02, volatility=0.15, inflation=0.02) == "Severe Market Downturn"


def test_classify_scenario_mixed_custom() -> None:
    """Verifies default case yields Mixed Custom Scenario."""
    assert classify_scenario(mean_return=0.06, volatility=0.12, inflation=0.025) == "Mixed Custom Scenario"


def test_classify_scenario_order_priority() -> None:
    """Verifies that scenario rules are evaluated in correct order.

    1. return < 0.04 and inflation > 0.04 (Stagflation)
    2. return > 0.10 and inflation < 0.02 (Disinflationary Growth)
    3. volatility > 0.20 (High Volatility Stress)
    4. return < 0.0 (Severe Market Downturn)
    """
    # Case A: volatility > 0.20 AND return < 0.0.
    # Volatility takes priority over return downturn, returning High Volatility Stress.
    assert classify_scenario(mean_return=-0.05, volatility=0.25, inflation=0.02) == "High Volatility Stress Scenario"

    # Case B: return < 0.04 and inflation > 0.04 AND return < 0.0.
    # Stagflation takes priority over return downturn, returning Stagflation.
    assert classify_scenario(mean_return=-0.01, volatility=0.15, inflation=0.05) == "Stagflation"


def test_classify_scenario_rejects_invalid_inputs() -> None:
    """Verifies classifier fails fast on NaN, Inf, or negative volatility."""
    for args in [
        (float("nan"), 0.12, 0.03),
        (0.07, float("inf"), 0.03),
        (0.07, 0.12, float("-inf")),
        (0.07, -0.01, 0.03),
    ]:
        with pytest.raises(ValueError):
            classify_scenario(*args)


def test_generate_analysis_stream_short_query() -> None:
    """Verifies that a short query (< 50 tokens) goes straight to CoT/SR generation."""
    # We mock requests.post to return a stream of chunks containing thought, reflection, and response.
    # We include prefix text before tags to test the yield of preceding buffer content.
    mock_chunks = [
        "Prefix text ", "<thought>", "Analyzing ", "parameters.", "</thought>",
        " Intermediate text ", "<reflection>", "No issues.", "</reflection>",
        " Extra text ", "<response>", "Strategy is safe.", "</response>"
    ]

    mock_resp = MagicMock()
    # iter_lines returns a list of byte strings
    lines = [json.dumps({"response": c, "done": False}).encode("utf-8") for c in mock_chunks]
    # Include an invalid json line to verify it is caught/ignored by raw_token_generator
    lines.insert(3, b"invalid json line string\n")
    lines.append(json.dumps({"response": "", "done": True}).encode("utf-8"))
    mock_resp.iter_lines.return_value = lines
    mock_resp.__enter__.return_value = mock_resp

    stats = {"success_probability": 0.95}

    with patch("requests.post", return_value=mock_resp) as mock_post:
        generator = generate_analysis_stream(prompt="Is 8% withdrawal safe?", stats=stats)
        results = list(generator)

        # Verify it called requests.post once
        mock_post.assert_called_once()

        # Verify the chunks are parsed into structured items
        thought_content = "".join([r["content"] for r in results if r["type"] == "thought"])
        reflection_content = "".join([r["content"] for r in results if r["type"] == "reflection"])
        response_content = "".join([r["content"] for r in results if r["type"] == "response"])

        assert "Analyzing parameters" in thought_content
        assert "No issues" in reflection_content
        # Response should contain the prefix text, intermediate text, extra text, and the response block
        assert "Prefix text" in response_content
        assert "Intermediate text" in response_content
        assert "Extra text" in response_content
        assert "Strategy is safe" in response_content


def test_generate_analysis_stream_long_query() -> None:
    """Verifies that a long query (> 50 tokens) is first decomposed into sub-questions."""
    # A query with > 50 words
    long_query = " ".join(["word"] * 55) + "?"

    # Side effect: first call returns decomposition, next two return stream
    def post_side_effect(url: str, **kwargs: object) -> MagicMock:
        payload = kwargs.get("json", {})
        assert isinstance(payload, dict)
        # Check if this is a decomposition request (stream is False)
        if payload.get("stream") is False:
            r = MagicMock()
            # We return a list containing an empty line, a digit dot list item, and a bullet list item
            r.json.return_value = {
                "response": "\n1. Sub-question 1?\n\n* Sub-question 2?\n"
            }
            return r
        # streaming response
        r = MagicMock()
        r.iter_lines.return_value = [
            json.dumps({"response": c, "done": False}).encode("utf-8")
            for c in ["<thought>", "think", "</thought>", "<response>", "ans", "</response>"]
        ]
        r.__enter__.return_value = r
        return r

    stats = {"success_probability": 0.8}

    with patch("requests.post", side_effect=post_side_effect) as mock_post:
        generator = generate_analysis_stream(prompt=long_query, stats=stats)
        results = list(generator)

        # Verify it called requests.post multiple times (1 for decomp, 2 for sub-questions)
        assert mock_post.call_count == 3

        # Verify that sub-question markers and streamed responses were yielded
        sub_questions = [r["content"] for r in results if r["type"] == "sub_question"]
        assert len(sub_questions) == 2
        assert "Sub-question 1?" in sub_questions[0]
        assert "Sub-question 2?" in sub_questions[1]
        responses = "".join(r["content"] for r in results if r["type"] == "response")
        assert responses == "ansans"


def test_generate_analysis_stream_fallback() -> None:
    """Verifies that if the LLM output does not contain xml tags, it defaults to response."""
    mock_chunks = ["Direct ", "answer ", "without ", "tags."]
    mock_resp = MagicMock()
    lines = [json.dumps({"response": c, "done": False}).encode("utf-8") for c in mock_chunks]
    lines.append(json.dumps({"response": "", "done": True}).encode("utf-8"))
    mock_resp.iter_lines.return_value = lines
    mock_resp.__enter__.return_value = mock_resp

    stats = {"success_probability": 0.9}

    with patch("requests.post", return_value=mock_resp):
        generator = generate_analysis_stream(prompt="Simple question", stats=stats)
        results = list(generator)

        # All output should be of type 'response'
        response_content = "".join([r["content"] for r in results if r["type"] == "response"])
        assert response_content == "Direct answer without tags."

        # No thoughts or reflections
        assert not any(r["type"] == "thought" for r in results)
        assert not any(r["type"] == "reflection" for r in results)


def test_generate_analysis_stream_connection_error() -> None:
    """Verifies that if connection to Ollama fails, it yields a graceful error response."""
    stats = {"success_probability": 0.85}
    with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        generator = generate_analysis_stream(prompt="Is my plan OK?", stats=stats)
        results = list(generator)

        # Verify we got a response chunk with the error message
        response_content = "".join([r["content"] for r in results if r["type"] == "response"])
        assert "Failed to connect" in response_content


def test_decompose_query_failure() -> None:
    """Verifies that if decomposition fails, it falls back to the original query."""
    with patch(
        "requests.post", side_effect=requests.exceptions.ConnectionError("Ollama down")
    ):
        questions = decompose_query("Some very long prompt that exceeds fifty words " * 10)
        assert len(questions) == 1
        assert "Some very long prompt" in questions[0]


def test_decompose_query_no_numbered_list() -> None:
    """Verifies that if decomposition returns plain text instead of a list, it falls back."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "Just some plain text paragraph describing questions."}

    with patch("requests.post", return_value=mock_resp):
        questions = decompose_query("Some very long prompt that exceeds fifty words " * 10)
        # Should fallback to the original prompt
        assert len(questions) == 1
        assert "Some very long prompt" in questions[0]


def test_parse_tokens_chunk_invariance() -> None:
    """Verifies parse_tokens produces identical clean blocks across any chunk boundary."""
    full_payload = (
        "<thought>Step 1: check bridge.</thought>"
        "<reflection>Verified arithmetic.</reflection>"
        "<response>Strategy is viable.</response>"
    )
    for chunk_size in (1, 2, 3, 5, 7, 13, 14, 16, 32, len(full_payload)):
        chunks = [
            full_payload[i : i + chunk_size]
            for i in range(0, len(full_payload), chunk_size)
        ]
        parsed = list(parse_tokens(iter(chunks)))
        thought = "".join(c["content"] for c in parsed if c["type"] == "thought")
        reflection = "".join(c["content"] for c in parsed if c["type"] == "reflection")
        response = "".join(c["content"] for c in parsed if c["type"] == "response")

        assert thought == "Step 1: check bridge.", f"failed at chunk_size={chunk_size}"
        assert reflection == "Verified arithmetic.", f"failed at chunk_size={chunk_size}"
        assert response == "Strategy is viable.", f"failed at chunk_size={chunk_size}"


def test_parse_tokens_empty_tags_and_closing_opening_boundary() -> None:
    """Verifies closing+opening tag pairs and empty blocks never leak literal XML tags."""
    stream = ["<thought>hello", "</thought><reflection>check", "</reflection><response>ok</response>"]
    parsed = list(parse_tokens(iter(stream)))
    assert "".join(c["content"] for c in parsed if c["type"] == "thought") == "hello"
    assert "".join(c["content"] for c in parsed if c["type"] == "reflection") == "check"
    assert "".join(c["content"] for c in parsed if c["type"] == "response") == "ok"

    empty_stream = ["<thought></thought><reflection></reflection><response></response>"]
    assert list(parse_tokens(iter(empty_stream))) == []


def test_stream_cot_sr_closes_http_response_and_handles_midstream_error() -> None:
    """Verifies streaming responses use context manager and recover from mid-stream errors."""
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp

    def failing_iter_lines() -> Generator[bytes, None, None]:
        yield json.dumps({"response": "<response>Partial ", "done": False}).encode("utf-8")
        raise requests.exceptions.ChunkedEncodingError("connection reset mid-stream")

    mock_resp.iter_lines.side_effect = failing_iter_lines

    with patch("requests.post", return_value=mock_resp):
        chunks = list(generate_analysis_stream("Check bridge", {"success_probability": 0.9}))

    mock_resp.__enter__.assert_called_once()
    mock_resp.__exit__.assert_called_once()
    combined = "".join(c["content"] for c in chunks if c["type"] == "response")
    assert "Partial" in combined
    assert "interrupted" in combined.lower() or "error" in combined.lower()


def test_decompose_query_strict_list_parsing() -> None:
    """Verifies decompose_query strips N) prefixes, skips blanks, and ignores numeric prose."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": "1) First question?\n2) Second question?\n3. \n- \n* Third question?\n"
    }
    with patch("requests.post", return_value=mock_resp):
        qs = decompose_query("original")
    assert qs == ["First question?", "Second question?", "Third question?"]

    mock_prose = MagicMock()
    mock_prose.json.return_value = {"response": "2026 inflation outlook is uncertain."}
    with patch("requests.post", return_value=mock_prose):
        qs_prose = decompose_query("original query")
    assert qs_prose == ["original query"]


def test_generate_analysis_stream_forwards_chat_history() -> None:
    """Verifies prior RAM chat history is included in the Ollama prompt."""
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.iter_lines.return_value = [
        json.dumps({"response": "<response>Updated answer.</response>", "done": False}).encode(
            "utf-8"
        )
    ]
    history = [
        {"role": "user", "content": "Is a 5-year bridge safe?"},
        {"role": "assistant", "content": "It has an 85% success rate."},
    ]

    with patch("requests.post", return_value=mock_resp) as mock_post:
        chunks = list(
            generate_analysis_stream(
                prompt="What if I extend it by 2 years?",
                stats={"success_probability": 0.85},
                chat_history=history,
            )
        )

    assert "Updated answer." in "".join(c["content"] for c in chunks if c["type"] == "response")
    sent_json = mock_post.call_args.kwargs["json"]
    assert "messages" in sent_json
    joined_msgs = " ".join(str(m.get("content", "")) for m in sent_json["messages"])
    assert "Is a 5-year bridge safe?" in joined_msgs
    assert "It has an 85% success rate." in joined_msgs


def test_stream_cot_sr_streams_ollama_native_thinking_field() -> None:
    """Verifies Ollama's native 'thinking' JSON field streams as 'thought' chunks."""
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.iter_lines.return_value = [
        json.dumps({"thinking": "Native step 1. ", "response": "", "done": False}).encode("utf-8"),
        json.dumps({"thinking": "Native step 2.", "response": "", "done": False}).encode("utf-8"),
        json.dumps({"thinking": "", "response": "<reflection>Checked.</reflection>", "done": False}).encode("utf-8"),
        json.dumps({"thinking": "", "response": "<response>Final answer.</response>", "done": True}).encode("utf-8"),
    ]

    with patch("requests.post", return_value=mock_resp):
        chunks = list(generate_analysis_stream("Explain risk", {"success_probability": 0.72}))

    thought = "".join(c["content"] for c in chunks if c["type"] == "thought")
    reflection = "".join(c["content"] for c in chunks if c["type"] == "reflection")
    response = "".join(c["content"] for c in chunks if c["type"] == "response")

    assert thought == "Native step 1. Native step 2."
    assert reflection == "Checked."
    assert response == "Final answer."


def test_filter_chat_models_excludes_embedding_models() -> None:
    """Verifies filter_chat_models hides embedding-only models unless no chat models exist."""
    models = [
        "gemma4:e4b",
        "bge-m3:latest",
        "qwen3-embedding:4b",
        "nomic-embed-text:latest",
        "llama3:latest",
    ]
    assert filter_chat_models(models) == ["gemma4:e4b", "llama3:latest"]
    # Fallback to original list if all models are embedding-only
    only_embed = ["bge-m3:latest", "qwen3-embedding:4b"]
    assert filter_chat_models(only_embed) == only_embed


def test_run_what_if_simulation_computes_exact_deltas() -> None:
    """Verifies local Polars What-If tool computes exact deltas and rejects bad overrides safely."""
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=6_000.0,
        simulation_duration_months=240,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=500,
        seed=42,
    )
    res = run_what_if_simulation(base_cfg, {"monthly_withdrawal": 3_500.0})
    assert "error" not in res
    assert res["what_if_success_probability"] >= res["baseline_success_probability"]
    assert res["delta_median_ending_balance"] > 0.0

    bad = run_what_if_simulation(base_cfg, {"starting_principal": -500.0})
    assert "error" in bad


def test_generate_analysis_stream_executes_what_if_tool_call() -> None:
    """Verifies /api/chat executes simulate_what_if tool_calls locally and grounds final reply."""
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=6_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=200,
        seed=42,
    )
    calls: list[dict[str, object]] = []

    def chat_side_effect(url: str, **kwargs: object) -> MagicMock:
        payload = kwargs.get("json", {})
        assert isinstance(payload, dict)
        calls.append({"url": url, "json": payload})
        resp = MagicMock()
        resp.__enter__.return_value = resp
        if len(calls) == 1:
            # Model requests simulate_what_if tool call
            resp.iter_lines.return_value = [
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "simulate_what_if",
                                        "arguments": {"monthly_withdrawal": 4000},
                                    }
                                }
                            ],
                        },
                        "done": True,
                    }
                ).encode("utf-8")
            ]
        else:
            # Second call receives role: tool result and streams grounded CoT/SR/Response
            resp.iter_lines.return_value = [
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "thinking": "Comparing tool output.",
                            "content": "<reflection>Numbers match Polars.</reflection>"
                            "<response>Cutting bridge spend to $5,000 improves survival.</response>",
                        },
                        "done": True,
                    }
                ).encode("utf-8")
            ]
        return resp

    with patch("requests.post", side_effect=chat_side_effect):
        chunks = list(
            generate_analysis_stream(
                prompt="What if I cut bridge spending to $5,000?",
                stats={"success_probability": 0.8},
                model="gemma4:e4b",
                base_config=base_cfg,
            )
        )

    assert len(calls) == 2
    assert str(calls[0]["url"]).endswith("/api/chat")
    assert any(c["type"] == "tool_result" for c in chunks)
    assert "Cutting bridge spend to $5,000" in "".join(
        c["content"] for c in chunks if c["type"] == "response"
    )
    second_payload = calls[1]["json"]
    assert isinstance(second_payload, dict)
    assert any(m.get("role") == "tool" for m in second_payload["messages"])


def test_generate_analysis_stream_falls_back_when_model_lacks_tool_support() -> None:
    """Verifies HTTP 400 tool-unsupported response retries /api/chat without tools."""
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=5_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    call_payloads: list[dict[str, object]] = []

    def fallback_side_effect(url: str, **kwargs: object) -> MagicMock:
        payload = kwargs.get("json", {})
        assert isinstance(payload, dict)
        call_payloads.append(payload)
        resp = MagicMock()
        resp.__enter__.return_value = resp
        if "tools" in payload:
            http_err = requests.exceptions.HTTPError("400 Bad Request: does not support tools")
            err_resp = MagicMock(status_code=400)
            http_err.response = err_resp
            resp.raise_for_status.side_effect = http_err
            return resp
        resp.iter_lines.return_value = [
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "<response>Fallback chat works.</response>",
                    },
                    "done": True,
                }
            ).encode("utf-8")
        ]
        return resp

    with patch("requests.post", side_effect=fallback_side_effect):
        chunks = list(
            generate_analysis_stream(
                prompt="Summarize my plan.",
                stats={"success_probability": 0.9},
                model="legacy-model",
                base_config=base_cfg,
            )
        )

    assert len(call_payloads) == 2
    assert "tools" in call_payloads[0]
    assert "tools" not in call_payloads[1]
    assert "Fallback chat works." in "".join(
        c["content"] for c in chunks if c["type"] == "response"
    )


async def test_afetch_ollama_models_filters_and_caches() -> None:
    """Verifies afetch_ollama_models filters embedding models and caches via TTL."""
    clear_ollama_model_cache()
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.path.endswith("/api/tags")
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "gemma4:e4b"},
                    {"name": "bge-m3:latest"},
                    {"name": "qwen3-embedding:4b"},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        m1 = await afetch_ollama_models(client=client)
        m2 = await afetch_ollama_models(client=client)
    assert m1 == ["gemma4:e4b"]
    assert m2 == ["gemma4:e4b"]
    assert call_count == 1
    clear_ollama_model_cache()


async def test_astream_analysis_with_what_if_tool_and_native_thinking() -> None:
    """Verifies native async httpx streaming handles tool calls, thinking, and XML tags."""
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=6_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=200,
        seed=42,
    )
    requests_seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        if len(requests_seen) == 1:
            ndjson = (
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "simulate_what_if",
                                        "arguments": {"monthly_withdrawal": 4500},
                                    }
                                }
                            ],
                        },
                        "done": True,
                    }
                )
                + "\n"
            )
            return httpx.Response(200, content=ndjson.encode("utf-8"))
        ndjson = "\n".join(
            [
                json.dumps(
                    {"message": {"role": "assistant", "thinking": "Async step 1.", "content": ""}}
                ),
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<reflection>Verified.</reflection>"
                            "<response>Async What-If shows higher survival.</response>",
                        },
                        "done": True,
                    }
                ),
            ]
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        chunks = [
            chunk
            async for chunk in astream_analysis(
                prompt="What if I drop bridge spend to $4,500?",
                stats={"success_probability": 0.78},
                model="gemma4:e4b",
                base_config=base_cfg,
                client=client,
            )
        ]

    assert len(requests_seen) == 2
    assert any(c["type"] == "tool_result" for c in chunks)
    assert "Async step 1." in "".join(c["content"] for c in chunks if c["type"] == "thought")
    assert "Verified." in "".join(c["content"] for c in chunks if c["type"] == "reflection")
    assert "Async What-If shows higher survival." in "".join(
        c["content"] for c in chunks if c["type"] == "response"
    )


async def test_astream_analysis_tool_fallback_and_connection_error() -> None:
    """Verifies async httpx retries on HTTP 400 tool error and handles offline errors."""
    base_cfg = SimulationConfig(
        starting_principal=500_000.0,
        monthly_withdrawal=2_500.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen += 1
        body = json.loads(request.content.decode("utf-8"))
        if "tools" in body:
            return httpx.Response(400, json={"error": "does not support tools"})
        ndjson = json.dumps(
            {"message": {"role": "assistant", "content": "<response>Async fallback OK.</response>"}}
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        chunks = [
            c
            async for c in astream_analysis(
                "Explain scenario.", {"success_probability": 0.9}, base_config=base_cfg, client=client
            )
        ]
    assert seen == 2
    assert "Async fallback OK." in "".join(c["content"] for c in chunks if c["type"] == "response")

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        err_chunks = [
            c async for c in astream_analysis("Hi", {"success_probability": 0.9}, client=client)
        ]
    assert "Failed to connect" in "".join(
        c["content"] for c in err_chunks if c["type"] == "response"
    )


async def test_astream_analysis_decomposes_long_prompt_and_offline_tags() -> None:
    """Verifies >50-word prompts invoke adecompose_query and offline tags return []."""
    clear_ollama_model_cache()
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/api/tags"):
            raise httpx.ConnectError("Ollama offline")
        if request.url.path.endswith("/api/generate"):
            return httpx.Response(200, json={"response": "1. Check bridge risk.\n2. Check inflation."})
        ndjson = json.dumps(
            {"message": {"role": "assistant", "content": "<response>Sub-answer.</response>"}}
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    long_prompt = " ".join(["word"] * 55)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await afetch_ollama_models(client=client) == []
        chunks = [
            c async for c in astream_analysis(long_prompt, {"success_probability": 0.8}, client=client)
        ]

    sub_qs = [c["content"] for c in chunks if c["type"] == "sub_question"]
    assert sub_qs == ["Check bridge risk.", "Check inflation."]
    assert "/api/generate" in seen_paths


async def test_astream_analysis_executes_solver_and_sensitivity_tools() -> None:
    """Verifies Ollama can invoke solve_safe_monthly_withdrawal and run_sensitivity_scan tools."""
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=5_500.0,
        simulation_duration_months=240,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=300,
        seed=42,
    )
    requests_seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        if len(requests_seen) == 1:
            ndjson = (
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "solve_safe_monthly_withdrawal",
                                        "arguments": {"target_success_probability": 0.90},
                                    }
                                },
                                {
                                    "function": {
                                        "name": "run_sensitivity_scan",
                                        "arguments": {},
                                    }
                                },
                            ],
                        },
                        "done": True,
                    }
                )
                + "\n"
            )
            return httpx.Response(200, content=ndjson.encode("utf-8"))
        ndjson = json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "<response>Safe spend and sensitivity levers verified.</response>",
                },
                "done": True,
            }
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        chunks = [
            c
            async for c in astream_analysis(
                "What is my max safe spend for 90% and my biggest risk?",
                {"success_probability": 0.70},
                model="gemma4:e4b",
                base_config=base_cfg,
                client=client,
            )
        ]

    assert len(requests_seen) == 2
    first_tools = requests_seen[0].get("tools", [])
    assert isinstance(first_tools, list)
    tool_names = {t["function"]["name"] for t in first_tools if isinstance(t, dict)}
    assert tool_names == {
        "simulate_what_if",
        "solve_safe_monthly_withdrawal",
        "run_sensitivity_scan",
    }

    tool_cards = [c["content"] for c in chunks if c["type"] == "tool_result"]
    assert len(tool_cards) == 2
    assert any("Safe-Spend Solver" in card for card in tool_cards)
    assert any("Sensitivity Scan" in card for card in tool_cards)
