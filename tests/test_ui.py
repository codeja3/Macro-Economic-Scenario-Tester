"""Headless UI tests for the MEST Streamlit dashboard using AppTest."""

from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "src" / "mest" / "ui" / "dashboard.py"


@pytest.fixture(autouse=True)
def clear_streamlit_cache() -> None:
    """Clears Streamlit's data cache between UI tests for deterministic isolation."""
    st.cache_data.clear()


def _mock_ollama_tags(models: list[str]) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"models": [{"name": m} for m in models]}
    return resp


def test_dashboard_privacy_no_external_urls_or_pandas() -> None:
    """Verifies dashboard adheres to local-only privacy, Polars-only, and non-deprecated API."""
    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in source
    assert "import pandas" not in source
    assert "use_container_width" not in source


def test_dashboard_loads_from_arbitrary_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies dashboard resolves historical_regimes.csv regardless of process CWD."""
    monkeypatch.chdir(tmp_path)
    with patch("requests.get", return_value=_mock_ollama_tags(["llama3:latest"])):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0


def test_dashboard_caches_ollama_model_discovery() -> None:
    """Verifies get_ollama_models is cached across widget reruns."""
    with patch("requests.get", return_value=_mock_ollama_tags(["llama3:latest"])) as mock_get:
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        # Trigger a rerun by modifying a slider
        at.sidebar.slider[0].set_value(1_500_000).run()
    assert len(at.exception) == 0
    assert mock_get.call_count <= 1


def test_dashboard_bootstrap_mode_equity_slider_and_macro_payload() -> None:
    """Verifies bootstrap mode exposes equity weight slider and passes full macro stats to LLM."""
    captured: list[dict[str, Any]] = []

    def fake_stream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        chat_history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> Generator[dict[str, str], None, None]:
        captured.append({"prompt": prompt, "stats": stats, "model": model, "history": chat_history})
        yield {"type": "thought", "content": "Thinking."}
        yield {"type": "reflection", "content": "Checked."}
        yield {"type": "response", "content": "Bootstrap summary."}

    with (
        patch("requests.get", return_value=_mock_ollama_tags(["llama3:latest"])),
        patch("mest.llm.orchestrator.generate_analysis_stream", side_effect=fake_stream),
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        # Switch to historical_bootstrap
        at.sidebar.selectbox[0].select("historical_bootstrap").run()
        assert len(at.exception) == 0
        slider_labels = [s.label for s in at.sidebar.slider]
        assert any("equity" in lbl.lower() for lbl in slider_labels)

        # Trigger baseline analysis button
        run_btn = next(b for b in at.button if "analysis" in b.label.lower())
        run_btn.click().run()

    assert len(captured) == 1
    stats = captured[0]["stats"]
    assert "mean_return_annual" in stats
    assert "volatility_annual" in stats
    assert "inflation_annual" in stats
    assert "equity_weight" in stats
    # Empirical historical return/volatility must be non-zero (not dummy 0.0)
    assert stats["mean_return_annual"] != 0.0
    assert stats["volatility_annual"] != 0.0


def test_dashboard_chat_forwards_ram_history_and_handles_subquestions() -> None:
    """Verifies multi-turn chat forwards RAM history and persists decomposed sub-questions."""
    captured_histories: list[list[dict[str, str]] | None] = []

    def fake_stream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        chat_history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> Generator[dict[str, str], None, None]:
        captured_histories.append(list(chat_history) if chat_history is not None else None)
        yield {"type": "sub_question", "content": "Sub-Q 1?"}
        yield {"type": "thought", "content": "Thought 1."}
        yield {"type": "reflection", "content": "Reflection 1."}
        yield {"type": "response", "content": "Answer 1."}

    with (
        patch("requests.get", return_value=_mock_ollama_tags(["llama3:latest"])),
        patch("mest.llm.orchestrator.generate_analysis_stream", side_effect=fake_stream),
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        at.chat_input[0].set_value("First question?").run()
        at.chat_input[0].set_value("Follow-up question?").run()

    assert len(at.exception) == 0
    assert len(captured_histories) == 2
    # Second turn must receive the first user+assistant exchange as chat history
    second_history = captured_histories[1]
    assert second_history is not None
    assert any(m["content"] == "First question?" for m in second_history)
    assert any("Answer 1." in m["content"] for m in second_history)
    # Assistant message persisted sub_questions
    assistant_msgs = [m for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 2
    assert "Sub-Q 1?" in assistant_msgs[0]["content"]


def test_dashboard_ollama_offline_fallback() -> None:
    """Verifies dashboard handles offline Ollama gracefully with manual model text input."""
    with patch(
        "requests.get", side_effect=requests.exceptions.ConnectionError("Ollama offline")
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
    assert len(at.exception) == 0
    assert len(at.warning) >= 1
    assert any(ti.label == "AI Analyst Model" for ti in at.sidebar.text_input)


def test_dashboard_chat_input_is_top_level_and_baseline_persists() -> None:
    """Verifies chat_input is at top level (not hidden in st.tabs) and baseline persists on chat."""

    def fake_stream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        chat_history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> Generator[dict[str, str], None, None]:
        yield {"type": "thought", "content": "Thought."}
        yield {"type": "reflection", "content": "Reflection."}
        yield {"type": "response", "content": f"Reply to: {prompt[:15]}"}

    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    assert "st.tabs(" not in source

    with (
        patch("requests.get", return_value=_mock_ollama_tags(["gemma4:e4b"])),
        patch("mest.llm.orchestrator.generate_analysis_stream", side_effect=fake_stream),
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        # Chat input must exist on initial view with zero tab clicks
        assert len(at.chat_input) == 1
        # Run baseline analysis, then ask a chat question — baseline must still persist
        run_btn = next(b for b in at.button if "analysis" in b.label.lower())
        run_btn.click().run()
        assert "baseline_analysis" in at.session_state
        at.chat_input[0].set_value("Why does it fail?").run()
        assert "baseline_analysis" in at.session_state
        assert len(at.session_state["messages"]) == 2


def test_dashboard_chat_receives_baseline_context_and_never_blank() -> None:
    """Verifies follow-up chat receives baseline analysis context and handles thought-only output."""
    captured_histories: list[list[dict[str, str]] | None] = []
    call_count = 0

    def fake_stream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        chat_history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> Generator[dict[str, str], None, None]:
        nonlocal call_count
        call_count += 1
        captured_histories.append(list(chat_history) if chat_history is not None else None)
        if call_count == 1:
            yield {"type": "response", "content": "Baseline says bridge risk is high."}
        else:
            # Simulate a thinking model that only emitted thought tokens
            yield {"type": "thought", "content": "Thought-only reasoning output."}

    with (
        patch("requests.get", return_value=_mock_ollama_tags(["gemma4:e4b"])),
        patch("mest.llm.orchestrator.generate_analysis_stream", side_effect=fake_stream),
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        run_btn = next(b for b in at.button if "analysis" in b.label.lower())
        run_btn.click().run()
        at.chat_input[0].set_value("How can I reduce that bridge risk?").run()

    assert len(at.exception) == 0
    assert len(captured_histories) == 2
    chat_hist = captured_histories[1]
    assert chat_hist is not None
    assert any("Baseline says bridge risk is high." in m["content"] for m in chat_hist)
    assistant_msgs = [m for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["content"].strip() != ""


def test_dashboard_filters_embedding_models_in_sidebar() -> None:
    """Verifies embedding-only Ollama models are excluded from the sidebar dropdown."""
    tags = _mock_ollama_tags(["gemma4:e4b", "bge-m3:latest", "qwen3-embedding:4b"])
    with patch("requests.get", return_value=tags):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
    assert len(at.exception) == 0
    model_box = next(s for s in at.sidebar.selectbox if s.label == "AI Analyst Model")
    assert model_box.options == ["gemma4:e4b"]


def test_dashboard_rolling_cohorts_and_block_size_and_chart_toggle() -> None:
    """Verifies rolling cohorts mode, bootstrap block size slider, and chart view toggle."""
    with patch("requests.get", return_value=_mock_ollama_tags(["gemma4:e4b"])):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()
        # Switch to historical_bootstrap -> block size slider visible
        at.sidebar.selectbox[0].select("historical_bootstrap").run()
        assert len(at.exception) == 0
        assert any("block" in s.label.lower() for s in at.sidebar.slider)

        # Switch to historical_rolling -> worst/best cohort dates displayed
        at.sidebar.selectbox[0].select("historical_rolling").run()
        assert len(at.exception) == 0
        info_and_caption = " ".join(
            [i.value for i in at.info] + [c.value for c in at.caption] + [m.value for m in at.markdown]
        )
        assert "worst" in info_and_caption.lower()
        assert "best" in info_and_caption.lower()

        # Toggle chart view between Percentile Fan Chart and 100 Sample Paths
        assert len(at.radio) >= 1
        at.radio[0].set_value("100 Sample Paths").run()
        assert len(at.exception) == 0


def test_dashboard_solver_and_scenario_comparison_and_tool_result() -> None:
    """Verifies Safe Withdrawal Solver, Scenario Pinning/Comparison, and What-If tool cards."""
    seen_base_configs: list[object] = []

    def fake_stream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        chat_history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> Generator[dict[str, str], None, None]:
        seen_base_configs.append(kwargs.get("base_config"))
        yield {"type": "tool_result", "content": "Verified Polars What-If: Success **92.0%** (+10.0 pp)"}
        yield {"type": "response", "content": "Based on Polars, cutting spend raises survival to 92%."}

    with (
        patch("requests.get", return_value=_mock_ollama_tags(["gemma4:e4b"])),
        patch("mest.llm.orchestrator.generate_analysis_stream", side_effect=fake_stream),
    ):
        at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
        at.run()

        # Pin current scenario
        pin_btn = next(b for b in at.button if "pin" in b.label.lower())
        pin_btn.click().run()
        assert len(at.exception) == 0
        assert len(at.session_state["saved_scenarios"]) == 1

        # Run Safe Bridge Withdrawal Solver
        solve_btn = next(b for b in at.button if "solve" in b.label.lower())
        solve_btn.click().run()
        assert len(at.exception) == 0
        assert "solver_result" in at.session_state

        # Chat What-If forwards base_config and renders tool_result
        at.chat_input[0].set_value("What if I reduce bridge spend?").run()
        assert len(at.exception) == 0
        assert seen_base_configs and seen_base_configs[-1] is not None
        assistant_msgs = [m for m in at.session_state["messages"] if m["role"] == "assistant"]
        assert "Verified Polars What-If" in assistant_msgs[-1]["content"]
