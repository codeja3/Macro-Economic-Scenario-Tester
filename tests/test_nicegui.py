"""Headless NiceGUI User tests for the MEST NiceGUI + Plotly frontend."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

from nicegui import ui
from nicegui.testing import user_simulation
import pytest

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
