"""Unit tests for pure-Python NiceGUI state/caching and Plotly chart builders."""

from pathlib import Path
from unittest.mock import patch

import plotly.graph_objects as go
import polars as pl
import pytest

from mest.core.simulator import SimulationConfig, run_simulation
from mest.ui.charts import build_percentile_fan_figure, build_sample_paths_figure
from mest.ui.state import (
    AppState,
    clear_caches,
    get_cached_simulation,
    get_historical_data,
)


def test_state_caches_data_and_simulation_and_resolves_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies package-anchored CSV loading and LRU simulation caching."""
    clear_caches()
    monkeypatch.chdir(tmp_path)
    df = get_historical_data()
    assert isinstance(df, pl.DataFrame)
    assert df.height > 1000

    cfg = SimulationConfig(
        starting_principal=500_000.0,
        bridge_duration_months=24,
        bridge_monthly_withdrawal=3_000.0,
        post_bridge_monthly_withdrawal=2_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    with patch("mest.ui.state.run_simulation", wraps=run_simulation) as spy_sim:
        r1 = get_cached_simulation(cfg)
        r2 = get_cached_simulation(cfg)
        assert r1 == r2
        assert spy_sim.call_count == 1
    clear_caches()


def test_app_state_config_comparison_and_chat_history() -> None:
    """Verifies AppState clamping, empirical historical stats, scenario pinning, and chat history."""
    hist_df = get_historical_data()
    state = AppState()
    state.simulation_duration_months = 60
    state.bridge_duration_months = 120  # exceeds duration -> must clamp
    state.simulation_mode = "historical_rolling"
    state.equity_weight_pct = 70

    cfg = state.build_config(hist_df)
    assert cfg.bridge_duration_months == 60
    assert cfg.equity_weight == pytest.approx(0.70)
    assert cfg.mean_return_annual != 0.0
    assert cfg.volatility_annual != 0.0

    res = run_simulation(cfg, historical_df=hist_df)
    payload = state.build_stats_payload(cfg, res)
    assert payload["simulation_mode"] == "historical_rolling"
    assert payload["worst_cohort_start_date"] is not None
    assert payload["regime_classification"]

    # Pin 4 scenarios -> caps at latest 3
    for i in range(4):
        state.pin_scenario(f"Plan {i + 1}", cfg, res)
    assert len(state.saved_scenarios) == 3
    assert state.saved_scenarios[0]["label"] == "Plan 2"

    rows = state.build_comparison_rows(cfg, res)
    assert len(rows) == 4  # Active + 3 pinned
    assert rows[0]["Scenario"] == "Active (Current)"

    state.clear_pinned()
    assert state.saved_scenarios == []

    # Chat history includes saved baseline analysis ahead of prior messages
    state.baseline_analysis = {"content": "Baseline insight.", "thought": "", "reflection": ""}
    state.messages.append({"role": "user", "content": "Prior Q?"})
    history = state.build_chat_history_for_llm()
    assert history[0] == {"role": "assistant", "content": "Baseline insight."}
    assert history[1] == {"role": "user", "content": "Prior Q?"}


def test_plotly_fan_and_sample_path_figures() -> None:
    """Verifies Plotly figure builders produce valid dark-themed fan and path figures."""
    cfg = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=2_500.0,
        post_bridge_monthly_withdrawal=1_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.05,
        volatility_annual=0.18,
        inflation_annual=0.03,
        num_paths=50,
        seed=42,
    )
    res = run_simulation(cfg)

    fan_fig = build_percentile_fan_figure(res)
    assert isinstance(fan_fig, go.Figure)
    trace_names = [str(t.name) for t in fan_fig.data]
    assert any("P50" in name or "Median" in name for name in trace_names)
    assert any("P10" in name for name in trace_names)
    assert len(fan_fig.data[0].x) == 61

    paths_fig = build_sample_paths_figure(res)
    assert isinstance(paths_fig, go.Figure)
    assert len(paths_fig.data) >= 2  # Success and/or Failed traces

    # Verify Polars-only & no Streamlit/external URLs in state.py and charts.py
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "mest" / "ui"
    for fname in ("state.py", "charts.py"):
        src = (ui_dir / fname).read_text(encoding="utf-8")
        assert "import pandas" not in src
        assert "import streamlit" not in src
        assert "fonts.googleapis.com" not in src
