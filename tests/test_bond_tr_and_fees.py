"""TDD tests for constant-maturity 10-Yr Treasury total return and expense-ratio fee drag."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mest.core.crises import run_crisis_overlays
from mest.core.data_loader import load_historical_data
from mest.core.simulator import (
    SimulationConfig,
    compute_historical_regime_stats,
    compute_treasury_10yr_total_returns,
    run_simulation,
)
from mest.core.solver import solve_safe_monthly_withdrawal
from mest.llm.orchestrator import run_what_if_simulation

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "historical_regimes.csv"


def test_treasury_10yr_total_returns_flat_rising_falling_and_zero_yield() -> None:
    """Verifies coupon + exact semiannual duration/convexity price return math."""
    # Flat 4% yield -> zero price change, exact monthly coupon 0.04 / 12
    flat = compute_treasury_10yr_total_returns(np.array([0.04, 0.04, 0.04]))
    assert flat.shape == (3,)
    assert np.allclose(flat, 0.04 / 12.0, rtol=1e-9)

    # Zero yield limit (0% -> 0%) -> 0.0 with no division-by-zero / NaN
    zeros = compute_treasury_10yr_total_returns(np.array([0.0, 0.0]))
    assert np.all(np.isfinite(zeros))
    assert np.allclose(zeros, 0.0)

    # Single-row edge case
    single = compute_treasury_10yr_total_returns(np.array([0.06]))
    assert single[0] == pytest.approx(0.06 / 12.0, rel=1e-9)

    # Sharp +100 bps rate jump in 1 month (3% -> 4%) causes ~7-9% bond price loss!
    rising = compute_treasury_10yr_total_returns(np.array([0.03, 0.04]))
    assert -0.095 < rising[1] < -0.070

    # Sharp -100 bps rate drop in 1 month (4% -> 3%) causes ~8-9.5% capital gain!
    falling = compute_treasury_10yr_total_returns(np.array([0.04, 0.03]))
    assert 0.075 < falling[1] < 0.105

    # Yield dropping to exactly 0.0 from 3% uses exact L'Hopital limit (no NaN)
    to_zero = compute_treasury_10yr_total_returns(np.array([0.03, 0.0]))
    assert np.isfinite(to_zero[1])
    assert to_zero[1] > 0.25


def test_treasury_10yr_total_returns_captures_2022_bond_crash() -> None:
    """Verifies real Shiller 2022 yields produce a realistic double-digit bond drawdown."""
    hist_df = load_historical_data(DATA_CSV)
    df_2021_2022 = hist_df.filter(
        (pl.col("date") >= "2021-12-01") & (pl.col("date") <= "2022-12-01")
    )
    yields = df_2021_2022["treasury_10yr_yield"].to_numpy()
    monthly_tr = compute_treasury_10yr_total_returns(yields)
    # Compound Jan 2022 through Dec 2022 (indices 1..12)
    annual_2022_return = float(np.prod(1.0 + monthly_tr[1:]) - 1.0)
    # Actual 2022 10-Yr Treasury total return was sharply negative (~-13% to -20%)
    assert -0.25 < annual_2022_return < -0.10

    # Historical regime stats on 100% bonds must reflect non-zero bond price volatility
    _, bond_vol, _ = compute_historical_regime_stats(df_2021_2022, equity_weight=0.0)
    assert bond_vol > 0.05


def test_annual_fee_rate_validation_and_exact_compounding() -> None:
    """Verifies annual_fee_rate bounds validation and exact 12-month compounding."""
    for bad_fee in (-0.001, 0.051, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="annual_fee_rate"):
            SimulationConfig(
                starting_principal=100_000.0,
                monthly_withdrawal=0.0,
                simulation_duration_months=60,
                simulation_mode="stochastic",
                mean_return_annual=0.0,
                volatility_annual=0.0,
                inflation_annual=0.0,
                annual_fee_rate=bad_fee,
            )

    # 0% return, 0% vol, 0% inflation, 0 withdrawals, 1.00% annual fee over 5 years (60 months)
    # must compound to exactly 100_000 * (0.99 ** 5)
    cfg = SimulationConfig(
        starting_principal=100_000.0,
        monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10,
        seed=42,
        annual_fee_rate=0.01,
    )
    res = run_simulation(cfg)
    assert res.median_ending_balance == pytest.approx(100_000.0 * (0.99 ** 5), rel=1e-9)


def test_annual_fee_rate_reduces_outcomes_across_modes_solver_crises_and_what_if() -> None:
    """Verifies fee drag reduces ending balances, safe spend, crisis balances, and What-If runs."""
    hist_df = load_historical_data(DATA_CSV)
    base_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=4_000.0,
        simulation_duration_months=240,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=500,
        seed=42,
        equity_weight=0.60,
        annual_fee_rate=0.0,
    )
    high_fee_cfg = SimulationConfig(**{**base_cfg.__dict__, "annual_fee_rate": 0.015})

    res_low = run_simulation(base_cfg, historical_df=hist_df)
    res_high = run_simulation(high_fee_cfg, historical_df=hist_df)
    assert res_high.median_ending_balance < res_low.median_ending_balance

    # Solver must yield a strictly lower safe monthly spend under 1.5% fee drag
    solve_low = solve_safe_monthly_withdrawal(base_cfg, target_success=0.90, historical_df=hist_df)
    solve_high = solve_safe_monthly_withdrawal(
        high_fee_cfg, target_success=0.90, historical_df=hist_df
    )
    assert solve_high.max_monthly_withdrawal < solve_low.max_monthly_withdrawal

    # Crisis overlay must reflect fee drag
    crises_low = run_crisis_overlays(base_cfg, hist_df, ("1973_oil_shock",))[0]
    crises_high = run_crisis_overlays(high_fee_cfg, hist_df, ("1973_oil_shock",))[0]
    assert crises_high.ending_balance <= crises_low.ending_balance
    if crises_low.survived:
        assert crises_high.ending_balance < crises_low.ending_balance

    # What-If LLM tool must accept annual_fee_rate override
    what_if = run_what_if_simulation(
        base_cfg, {"annual_fee_rate": 0.015}, historical_df=hist_df
    )
    assert "error" not in what_if
    assert float(what_if["what_if_median_ending_balance"]) < float(
        what_if["baseline_median_ending_balance"]
    )
    assert float(what_if["delta_median_ending_balance"]) < 0.0
