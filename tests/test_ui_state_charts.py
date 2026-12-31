"""Unit tests for pure-Python NiceGUI state/caching and Plotly chart builders."""

from pathlib import Path
from unittest.mock import patch

import plotly.graph_objects as go
import polars as pl
import pytest

from mest.core.cashflows import CashFlowEvent
from mest.core.crises import run_crisis_overlays
from mest.core.diagnostics import run_sensitivity_scan
from mest.core.simulator import SimulationConfig, run_simulation
from mest.ui.charts import (
    build_percentile_fan_figure,
    build_sample_paths_figure,
    build_sensitivity_tornado_figure,
)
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
        monthly_withdrawal=2_500.0,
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
    state.monthly_withdrawal = 4_200
    state.simulation_mode = "historical_rolling"
    state.equity_weight_pct = 70

    cfg = state.build_config(hist_df)
    assert cfg.monthly_withdrawal == pytest.approx(4_200.0)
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
        monthly_withdrawal=1_800.0,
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


def test_app_state_plan_json_roundtrip_and_validation() -> None:
    """Verifies schema-versioned JSON plan export/import roundtrip and error rejection."""
    hist_df = get_historical_data()
    state = AppState()
    state.starting_principal = 1_500_000
    state.monthly_withdrawal = 6_250
    state.simulation_mode = "historical_bootstrap"
    state.equity_weight_pct = 75
    state.annual_fee_pct = 0.65
    state.guardrail_enabled = True
    state.guardrail_drawdown_threshold_pct = 25
    state.guardrail_withdrawal_cut_pct = 15
    state.selected_crises = ["1966_stagflation", "2000_dotcom"]
    state.cash_flows = [
        CashFlowEvent("Social Security", "income", 2_800.0, 61, 360, inflation_adjusted=True),
        CashFlowEvent("Mortgage", "expense", 1_900.0, 1, 96, inflation_adjusted=False),
    ]

    json_str = state.export_plan_json()
    restored = AppState()
    restored.import_plan_json(json_str)

    assert restored.starting_principal == 1_500_000
    assert restored.monthly_withdrawal == 6_250
    assert restored.simulation_mode == "historical_bootstrap"
    assert restored.equity_weight_pct == 75
    assert restored.annual_fee_pct == pytest.approx(0.65)
    assert restored.guardrail_enabled is True
    assert restored.guardrail_drawdown_threshold_pct == 25
    assert restored.guardrail_withdrawal_cut_pct == 15
    assert restored.selected_crises == ["1966_stagflation", "2000_dotcom"]
    assert len(restored.cash_flows) == 2
    assert restored.cash_flows[0].name == "Social Security"
    assert restored.cash_flows[1].inflation_adjusted is False

    cfg = restored.build_config(hist_df)
    assert len(cfg.cash_flows) == 2
    assert cfg.guardrail_enabled is True
    assert cfg.annual_fee_rate == pytest.approx(0.0065)

    # Invalid JSON / wrong schema must raise ValueError cleanly
    with pytest.raises(ValueError, match="Invalid"):
        restored.import_plan_json("{not valid json")
    with pytest.raises(ValueError, match="schema_version"):
        restored.import_plan_json('{"schema_version": 999}')


def test_plotly_fan_chart_renders_named_historical_crisis_overlays() -> None:
    """Verifies build_percentile_fan_figure overlays named crisis trajectories cleanly."""
    hist_df = get_historical_data()
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=4_500.0,
        simulation_duration_months=360,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    res = run_simulation(cfg)
    overlays = run_crisis_overlays(cfg, hist_df, ("1966_stagflation", "2000_dotcom"))

    fig = build_percentile_fan_figure(res, crisis_overlays=overlays)
    trace_names = [str(t.name) for t in fig.data]
    assert any("1966 Stagflation" in name for name in trace_names)
    assert any("2000 Dot-Com" in name for name in trace_names)


def test_plotly_sensitivity_tornado_figure() -> None:
    """Verifies build_sensitivity_tornado_figure builds a horizontal diverging bar chart."""
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=5_000.0,
        simulation_duration_months=240,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=500,
        seed=42,
    )
    scan = run_sensitivity_scan(cfg, scan_paths=300)
    fig = build_sensitivity_tornado_figure(scan)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert all(t.orientation == "h" for t in fig.data)
    assert len(fig.data[0].y) == len(scan.bars)
