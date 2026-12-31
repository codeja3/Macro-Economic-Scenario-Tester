"""Headless NiceGUI User tests for the MEST NiceGUI + Plotly frontend."""

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from nicegui import ui
from nicegui.testing import user_simulation
import pytest

from mest.core.data_loader import DataLoaderError
from mest.ui.app import build_dashboard_page
from mest.ui.state import clear_caches


@pytest.fixture(autouse=True)
def reset_ui_caches() -> None:
    """Clears LRU caches between NiceGUI tests for deterministic isolation."""
    clear_caches()


def test_nicegui_modules_privacy_no_external_urls_pandas_or_streamlit() -> None:
    """Verifies all NiceGUI UI modules have zero external fonts/CDNs, Pandas, or Streamlit."""
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "mest" / "ui"
    required_files = [
        ui_dir / "app.py",
        ui_dir / "state.py",
        ui_dir / "charts.py",
        ui_dir / "components" / "sidebar.py",
        ui_dir / "components" / "metrics.py",
        ui_dir / "components" / "planning.py",
        ui_dir / "components" / "diagnostics.py",
        ui_dir / "components" / "workbench.py",
        ui_dir / "components" / "analyst.py",
    ]
    for fp in required_files:
        assert fp.exists(), f"Missing NiceGUI module: {fp}"
        src = fp.read_text(encoding="utf-8")
        assert "fonts.googleapis.com" not in src
        assert "import pandas" not in src
        assert "import streamlit" not in src


async def test_nicegui_loads_from_arbitrary_cwd_and_shows_kpis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies NiceGUI page renders banner, 5 KPI cards, and Plotly chart from any CWD."""
    monkeypatch.chdir(tmp_path)
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("MEST")
            await user.should_see("Success Probability")
            await user.should_see("Median End Balance")
            await user.should_see("Worst 10% Balance")
            await user.should_see("Best 10% Balance")
            await user.should_see("Avg Failure Month")
            assert len(list(user.find(ui.plotly).elements)) >= 1


async def test_nicegui_modes_rolling_extremes_and_chart_toggle() -> None:
    """Verifies switching modes shows block size, rolling cohort dates, and chart toggle."""
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")

            mode_select = next(
                el
                for el in user.find(ui.select).elements
                if el._props.get("label") == "Simulation Mode"
            )
            mode_select.set_value("historical_bootstrap")
            await user.should_see("Bootstrap Block Size (Months)")
            await user.should_see("Equity Allocation (% S&P 500)")

            mode_select.set_value("historical_rolling")
            await user.should_see("Worst cohort started")
            await user.should_see("Best cohort started")

            # Toggle chart view to 100 Sample Paths
            chart_toggle = next(iter(user.find(ui.toggle).elements))
            chart_toggle.set_value("100 Sample Paths")
            await user.should_see("100 Sample Paths")


async def test_nicegui_ollama_offline_fallback() -> None:
    """Verifies offline Ollama displays warning and manual model input."""
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=[])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("No local Ollama models detected")
            model_inputs = [
                el
                for el in user.find(ui.input).elements
                if el._props.get("label") == "AI Analyst Model"
            ]
            assert len(model_inputs) == 1


async def test_nicegui_workbench_solver_and_scenario_comparison() -> None:
    """Verifies Safe Bridge Withdrawal Solver and Side-by-Side Scenario Comparison."""
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("Decision Workbench")

            # Pin current scenario
            user.find("Pin Current Scenario").click()
            comp_table = None
            for _ in range(10):
                matches = [
                    t
                    for t in user.find(ui.table).elements
                    if t._props.get("row-key") == "Scenario"
                ]
                if matches:
                    comp_table = matches[0]
                    break
                await asyncio.sleep(0.05)
            assert comp_table is not None
            assert [r["Scenario"] for r in comp_table.rows] == ["Active (Current)", "Plan 1"]

            # Clear pinned scenarios
            user.find("Clear Pinned").click()
            await user.should_see("Pin up to 3 scenarios")

            # Run Safe Monthly Spending Solver on default parameters ($1M / 360mo -> feasible!)
            user.find("Solve Max Safe Monthly Spend").click()
            await user.should_see("Max Safe Monthly Spend:", retries=20)

            # Increase principal to $2M and wait for workbench refresh to clear stale solver result
            principal_slider = next(
                el
                for el in user.find(ui.slider).elements
                if el._props.get("min") == 100_000 and el._props.get("max") == 5_000_000
            )
            principal_slider.set_value(2_000_000)
            await user.should_see("$2,000,000")
            await user.should_see("Click below to binary-search")

            target_slider = next(
                el
                for el in user.find(ui.slider).elements
                if el._props.get("min") == 70 and el._props.get("max") == 100
            )
            target_slider.set_value(80)
            await user.should_see("80%")
            user.find("Solve Max Safe Monthly Spend").click()
            await user.should_see("Max Safe Monthly Spend:", retries=20)


async def test_nicegui_async_analyst_baseline_chat_memory_and_what_if_cards() -> None:
    """Verifies baseline analysis, multi-turn RAM chat with baseline context, and What-If cards."""
    captured: list[dict[str, Any]] = []

    async def fake_astream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, str], None]:
        chat_history = kwargs.get("chat_history")
        captured.append(
            {
                "prompt": prompt,
                "stats": stats,
                "model": model,
                "chat_history": list(chat_history) if chat_history else [],
                "base_config": kwargs.get("base_config"),
            }
        )
        if len(captured) == 1:
            yield {"type": "thought", "content": "Analyzing baseline."}
            yield {"type": "reflection", "content": "Baseline math verified."}
            yield {"type": "response", "content": "Baseline shows moderate bridge risk."}
        else:
            yield {"type": "tool_result", "content": "Verified Polars What-If: Success 94.0% (+12.0 pp)"}
            yield {"type": "response", "content": "Cutting bridge spend raises survival to 94%."}

    with (
        patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])),
        patch("mest.ui.components.analyst.astream_analysis", side_effect=fake_astream),
    ):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("AI Scenario Analyst")

            # Run baseline analysis and verify discreet Reasoning modal displays CoT + SR
            user.find("Run AI Scenario Analysis").click()
            await user.should_see("Baseline shows moderate bridge risk.")
            user.find("Reasoning").click()
            await user.should_see("Analyzing baseline.")
            await user.should_see("Baseline math verified.")

            # Send follow-up What-If question from pinned chat bar
            chat_input = next(
                el
                for el in user.find(ui.input).elements
                if "Ask a question" in str(el._props.get("placeholder", ""))
            )
            chat_input.set_value("What if I cut bridge spending to $4,500?")
            user.find("Send").click()

            await user.should_see("Verified Polars What-If: Success 94.0%")
            await user.should_see("Cutting bridge spend raises survival to 94%.")
            # Baseline narrative stays visible
            await user.should_see("Baseline shows moderate bridge risk.")

    assert len(captured) == 2
    assert captured[1]["base_config"] is not None
    assert any(
        "Baseline shows moderate bridge risk." in m["content"]
        for m in captured[1]["chat_history"]
    )


async def test_nicegui_thought_only_fallback_and_sub_questions() -> None:
    """Verifies sub-question rendering and non-blank fallback for thought-only models."""

    async def fake_astream(
        prompt: str,
        stats: dict[str, Any],
        model: str = "llama3",
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, str], None]:
        yield {"type": "sub_question", "content": "Part 1: Bridge impact?"}
        yield {"type": "thought", "content": "Thought-only reasoning output."}

    with (
        patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])),
        patch("mest.ui.components.analyst.astream_analysis", side_effect=fake_astream),
    ):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            chat_input = next(
                el
                for el in user.find(ui.input).elements
                if "Ask a question" in str(el._props.get("placeholder", ""))
            )
            chat_input.set_value("Multi-part question?")
            user.find("Send").click()
            await user.should_see("Part 1: Bridge impact?")
            await user.should_see("Thought-only reasoning output.")


async def test_nicegui_data_loader_error_shows_graceful_banner() -> None:
    """Verifies DataLoaderError renders a clear error banner without crashing."""
    with patch(
        "mest.ui.app.get_historical_data",
        side_effect=DataLoaderError("Corrupt historical CSV"),
    ):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("Failed to load historical data: Corrupt historical CSV")


async def test_nicegui_phase8_cashflows_guardrails_crises_and_plan_actions() -> None:
    """Verifies Cash-Flow presets, Dynamic Guardrails, Crisis Overlays, and Save/Load buttons."""
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("Cash Flows & Guardrails")
            await user.should_see("Historical Crisis Overlays")
            await user.should_see("Annual Portfolio Fee / ER (%)")
            await user.should_see("Save Plan")
            await user.should_see("Load Plan")

            # Add quick Social Security preset
            user.find("+ Social Security").click()
            await user.should_see("COLA")

            # Enable Dynamic Spending Guardrails switch
            guardrail_switch = next(
                el
                for el in user.find(ui.switch).elements
                if "Bear-Market Guardrails" in str(el.text)
            )
            guardrail_switch.set_value(True)
            await user.should_see("Avg Spending Cut")

            # Toggle 1966 Stagflation historical crisis overlay onto the Plotly fan chart
            user.find("1966 Stagflation").click()
            await user.should_see("1966-01-01")


async def test_nicegui_phase10_multitab_stress_lab_tornado_and_ledger() -> None:
    """Verifies 4-tab navigation, Sensitivity Tornado execution, and Annual Cash-Flow Ledger."""
    with patch("mest.ui.app.afetch_ollama_models", new=AsyncMock(return_value=["gemma4:e4b"])):
        async with user_simulation(build_dashboard_page) as user:
            await user.open("/")
            await user.should_see("Overview & Trajectory")
            await user.should_see("Cash Flows & Guardrails")
            await user.should_see("Stress Lab & Ledger")
            await user.should_see("AI Analyst")

            # Navigate to Stress Lab & Ledger tab
            user.find("Stress Lab & Ledger").click()
            await user.should_see("Sensitivity Tornado")
            await user.should_see("Year-by-Year Cash-Flow Ledger")
            await user.should_see("Export CSV")

            # Run Sensitivity Tornado scan off the event loop
            user.find("Run Sensitivity Scan").click()
            await user.should_see("Top Risk Driver:", retries=25)

            # Verify fine type-in boxes beside sliders accept exact values (e.g. $1,142,750 & 0.03%)
            principal_num = next(
                el
                for el in user.find(ui.number).elements
                if el._props.get("aria-label") == "Starting Principal ($)"
            )
            principal_num.set_value(1_142_750)
            await user.should_see("$1,142,750")

            fee_num = next(
                el
                for el in user.find(ui.number).elements
                if el._props.get("aria-label") == "Annual Portfolio Fee / ER (%)"
            )
            fee_num.set_value(0.03)
            await user.should_see("0.03%")
