"""TDD tests for named historical crisis overlays (`mest.core.crises`)."""

from pathlib import Path

import pytest

from mest.core.cashflows import CashFlowEvent
from mest.core.crises import (
    HISTORICAL_CRISES,
    CrisisOverlayResult,
    run_crisis_overlays,
)
from mest.core.data_loader import load_historical_data
from mest.core.simulator import SimulationConfig

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "historical_regimes.csv"


def test_crisis_catalog_contains_five_iconic_regimes() -> None:
    """Verifies the curated catalog exposes the 5 named U.S. historical crises."""
    ids = {c.crisis_id for c in HISTORICAL_CRISES}
    assert ids == {
        "1929_depression",
        "1966_stagflation",
        "1973_oil_shock",
        "2000_dotcom",
        "2008_gfc",
    }


def test_run_crisis_overlays_replays_full_and_partial_horizons_accurately() -> None:
    """Verifies 1966 full 360-month replay and 2000/2008 partial-horizon truncation."""
    hist_df = load_historical_data(DATA_CSV)
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=5_000.0,
        post_bridge_monthly_withdrawal=3_500.0,
        simulation_duration_months=360,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        equity_weight=0.60,
    )

    overlays = run_crisis_overlays(
        cfg, hist_df, crisis_ids=("1966_stagflation", "2000_dotcom", "2008_gfc")
    )
    assert len(overlays) == 3
    by_id: dict[str, CrisisOverlayResult] = {o.crisis_id: o for o in overlays}

    # 1966 has full 360 months available
    o_1966 = by_id["1966_stagflation"]
    assert o_1966.evaluated_months == 360
    assert o_1966.is_partial is False
    assert len(o_1966.months) == 361
    assert len(o_1966.balances) == 361
    assert o_1966.balances[0] == pytest.approx(1_000_000.0)

    # 2000 and 2008 hit the end of 2023-06-01 CSV (< 360 months) cleanly without crashing
    o_2000 = by_id["2000_dotcom"]
    assert 200 < o_2000.evaluated_months < 360
    assert o_2000.is_partial is True
    assert len(o_2000.balances) == o_2000.evaluated_months + 1

    o_2008 = by_id["2008_gfc"]
    assert 150 < o_2008.evaluated_months < 240
    assert o_2008.is_partial is True


def test_run_crisis_overlays_respects_cashflows_and_guardrails() -> None:
    """Verifies crisis replays honor added Social Security income and spending guardrails."""
    hist_df = load_historical_data(DATA_CSV)
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=360,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        equity_weight=0.60,
    )
    ss_cfg = SimulationConfig(
        **{
            **base_cfg.__dict__,
            "cash_flows": (
                CashFlowEvent("Social Security", "income", 2_500.0, start_month=61, end_month=360),
            ),
            "guardrail_enabled": True,
            "guardrail_drawdown_threshold": 0.20,
            "guardrail_withdrawal_cut": 0.15,
        }
    )

    base_1966 = run_crisis_overlays(base_cfg, hist_df, ("1966_stagflation",))[0]
    ss_1966 = run_crisis_overlays(ss_cfg, hist_df, ("1966_stagflation",))[0]

    assert ss_1966.ending_balance > base_1966.ending_balance or (
        ss_1966.survived and not base_1966.survived
    )


def test_run_crisis_overlays_rejects_unknown_id_and_handles_empty() -> None:
    """Verifies empty tuple returns [] and unknown crisis_id raises ValueError."""
    hist_df = load_historical_data(DATA_CSV)
    cfg = SimulationConfig(
        starting_principal=500_000.0,
        bridge_duration_months=0,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=2_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
    )
    assert run_crisis_overlays(cfg, hist_df, ()) == []
    with pytest.raises(ValueError, match="Unknown crisis"):
        run_crisis_overlays(cfg, hist_df, ("1999_fake_crisis",))
