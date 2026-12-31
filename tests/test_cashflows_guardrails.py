"""TDD tests for structured CashFlowEvent streams and dynamic spending guardrails."""

import time

import polars as pl
import pytest

from mest.core.cashflows import CashFlowEvent, build_cashflow_vectors
from mest.core.simulator import SimulationConfig, run_simulation


def test_cashflow_event_validation_rejects_bad_inputs() -> None:
    """Verifies CashFlowEvent enforces non-empty name, positive finite amount, and valid range."""
    with pytest.raises(ValueError, match="name"):
        CashFlowEvent(name="   ", kind="income", monthly_amount=1000.0, start_month=1, end_month=12)

    with pytest.raises(ValueError, match="kind"):
        CashFlowEvent(
            name="Bad",
            kind="bonus",  # type: ignore[arg-type]
            monthly_amount=1000.0,
            start_month=1,
            end_month=12,
        )

    with pytest.raises(ValueError, match="monthly_amount"):
        CashFlowEvent(name="Zero", kind="income", monthly_amount=0.0, start_month=1, end_month=12)

    with pytest.raises(ValueError, match="monthly_amount"):
        CashFlowEvent(
            name="NaN", kind="expense", monthly_amount=float("nan"), start_month=1, end_month=12
        )

    with pytest.raises(ValueError, match="start_month"):
        CashFlowEvent(name="BadStart", kind="income", monthly_amount=500.0, start_month=0, end_month=12)

    with pytest.raises(ValueError, match="end_month"):
        CashFlowEvent(name="BadEnd", kind="income", monthly_amount=500.0, start_month=24, end_month=12)


def test_build_cashflow_vectors_separates_real_and_nominal_and_clips_horizon() -> None:
    """Verifies COLA (real) vs fixed nominal vectors and lump-sum single-month events."""
    events = (
        CashFlowEvent("Social Security", "income", 2_000.0, start_month=13, end_month=120, inflation_adjusted=True),
        CashFlowEvent("Mortgage", "expense", 1_500.0, start_month=1, end_month=24, inflation_adjusted=False),
        CashFlowEvent("Roof Repair", "expense", 10_000.0, start_month=6, end_month=6, inflation_adjusted=True),
    )
    real_net, nom_net = build_cashflow_vectors(events, duration_months=60)
    assert real_net.shape == (60,)
    assert nom_net.shape == (60,)
    # Month 6 (index 5): Roof Repair (+$10k expense in real_net) + Mortgage (+$1.5k in nom_net)
    assert real_net[5] == pytest.approx(10_000.0)
    assert nom_net[5] == pytest.approx(1_500.0)
    # Month 13 (index 12): Social Security (-$2k net withdrawal in real_net)
    assert real_net[12] == pytest.approx(-2_000.0)
    # Month 25 (index 24): Mortgage ended
    assert nom_net[24] == pytest.approx(0.0)
    # Month 60 (index 59): Social Security still active (clipped cleanly from 120 to 60)
    assert real_net[59] == pytest.approx(-2_000.0)


def test_simulation_cashflows_income_improves_and_expense_reduces_balance() -> None:
    """Verifies COLA income raises ending balance and lumpy expense reduces it deterministically."""
    base_cfg = SimulationConfig(
        starting_principal=500_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=4_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.05,
        volatility_annual=0.0,
        inflation_annual=0.05,  # ~0% real return
        num_paths=10,
        seed=42,
    )
    ss_event = CashFlowEvent("Social Security", "income", 2_000.0, start_month=1, end_month=60)
    tuition_event = CashFlowEvent("Tuition", "expense", 50_000.0, start_month=12, end_month=12)

    base_res = run_simulation(base_cfg)
    ss_res = run_simulation(SimulationConfig(**{**base_cfg.__dict__, "cash_flows": (ss_event,)}))
    exp_res = run_simulation(SimulationConfig(**{**base_cfg.__dict__, "cash_flows": (tuition_event,)}))

    # 0% real return: $500k - 60 * $4k = $260k; with $2k/mo SS -> $380k; with $50k lump sum -> $210k
    assert base_res.median_ending_balance == pytest.approx(260_000.0, rel=1e-4)
    assert ss_res.median_ending_balance == pytest.approx(380_000.0, rel=1e-4)
    assert exp_res.median_ending_balance == pytest.approx(210_000.0, rel=1e-4)


def test_nominal_cashflow_erodes_with_inflation_unlike_cola() -> None:
    """Verifies fixed nominal income (inflation_adjusted=False) loses purchasing power under positive inflation."""
    base = SimulationConfig(
        starting_principal=300_000.0,
        bridge_duration_months=0,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=3_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.06,
        volatility_annual=0.0,
        inflation_annual=0.06,  # 0% real return, 6% inflation
        num_paths=5,
        seed=7,
    )
    cola_pension = CashFlowEvent("COLA Pension", "income", 2_000.0, 1, 120, inflation_adjusted=True)
    fixed_pension = CashFlowEvent("Fixed Pension", "income", 2_000.0, 1, 120, inflation_adjusted=False)

    res_cola = run_simulation(SimulationConfig(**{**base.__dict__, "cash_flows": (cola_pension,)}))
    res_fixed = run_simulation(SimulationConfig(**{**base.__dict__, "cash_flows": (fixed_pension,)}))

    assert res_cola.median_ending_balance > res_fixed.median_ending_balance + 40_000.0


def test_guardrails_validation_and_drawdown_survival_improvement() -> None:
    """Verifies guardrail bounds validation, deterministic spending cuts, and survival improvement."""
    with pytest.raises(ValueError, match="guardrail_drawdown_threshold"):
        SimulationConfig(
            starting_principal=500_000.0,
            bridge_duration_months=12,
            bridge_monthly_withdrawal=3_000.0,
            post_bridge_monthly_withdrawal=3_000.0,
            simulation_duration_months=60,
            simulation_mode="stochastic",
            mean_return_annual=0.06,
            volatility_annual=0.12,
            inflation_annual=0.03,
            guardrail_enabled=True,
            guardrail_drawdown_threshold=0.95,
        )

    with pytest.raises(ValueError, match="guardrail_withdrawal_cut"):
        SimulationConfig(
            starting_principal=500_000.0,
            bridge_duration_months=12,
            bridge_monthly_withdrawal=3_000.0,
            post_bridge_monthly_withdrawal=3_000.0,
            simulation_duration_months=60,
            simulation_mode="stochastic",
            mean_return_annual=0.06,
            volatility_annual=0.12,
            inflation_annual=0.03,
            guardrail_enabled=True,
            guardrail_withdrawal_cut=0.75,
        )

    cfg_off = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_500.0,
        post_bridge_monthly_withdrawal=4_500.0,
        simulation_duration_months=240,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=1_000,
        seed=42,
        guardrail_enabled=False,
    )
    cfg_on = SimulationConfig(
        **{
            **cfg_off.__dict__,
            "guardrail_enabled": True,
            "guardrail_drawdown_threshold": 0.20,
            "guardrail_withdrawal_cut": 0.20,
        }
    )

    res_off = run_simulation(cfg_off)
    res_on = run_simulation(cfg_on)

    assert res_off.average_spending_cut_pct == 0.0
    assert res_off.pct_paths_guardrail_triggered == 0.0
    assert res_on.success_probability > res_off.success_probability
    assert 0.0 < res_on.average_spending_cut_pct <= 20.0
    assert 0.0 < res_on.pct_paths_guardrail_triggered <= 1.0


def test_historical_mode_nominal_cashflow_and_performance_sla() -> None:
    """Verifies historical bootstrap supports nominal cashflows + guardrails within < 2s SLA."""
    hist_df = pl.DataFrame(
        {
            "date": [f"{1900 + i // 12:04d}-{(i % 12) + 1:02d}-01" for i in range(120)],
            "sp500_tr_return": [0.008 if i % 3 else -0.02 for i in range(120)],
            "cpi_index": [0.0025] * 120,
            "treasury_10yr_yield": [0.04] * 120,
        }
    )
    events = (
        CashFlowEvent("Social Security", "income", 2_500.0, 61, 360, inflation_adjusted=True),
        CashFlowEvent("Fixed Mortgage", "expense", 1_800.0, 1, 120, inflation_adjusted=False),
    )
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=360,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10_000,
        seed=42,
        cash_flows=events,
        guardrail_enabled=True,
        guardrail_drawdown_threshold=0.20,
        guardrail_withdrawal_cut=0.15,
    )
    t0 = time.perf_counter()
    res = run_simulation(cfg, historical_df=hist_df)
    elapsed = time.perf_counter() - t0
    assert res.num_evaluated_paths == 10_000
    assert elapsed < 2.0, f"10k x 360 simulation with cashflows+guardrails took {elapsed:.2f}s (> 2.0s SLA)"
