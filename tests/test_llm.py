"""Unit tests for the orchestration and LLM layer of MEST."""

from collections.abc import Generator
import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from mest.llm.classifier import classify_scenario
from mest.llm.orchestrator import decompose_query, generate_analysis_stream, parse_tokens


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
    sent_prompt = mock_post.call_args.kwargs["json"]["prompt"]
    assert "Is a 5-year bridge safe?" in sent_prompt
    assert "It has an 85% success rate." in sent_prompt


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
