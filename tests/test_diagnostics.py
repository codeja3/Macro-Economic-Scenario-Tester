"""TDD tests for Sensitivity Tornado scanning and Year-by-Year Cash-Flow Ledger."""

import csv
import io
from pathlib import Path
import time

import pytest

from mest.core.cashflows import CashFlowEvent
from mest.core.data_loader import load_historical_data
from mest.core.diagnostics import (
    AnnualLedgerRow,
    SensitivityScanResult,
    build_annual_ledger,
    ledger_to_csv,
    run_sensitivity_scan,
)
from mest.core.simulator import SimulationConfig, run_simulation

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "historical_regimes.csv"


def test_sensitivity_scan_stochastic_ranks_levers_and_meets_speed_budget() -> None:
    """Verifies stochastic Tornado scan returns sorted bars with correct directional signs."""
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=5_000.0,
        simulation_duration_months=300,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.14,
        inflation_annual=0.03,
        num_paths=10_000,
        seed=42,
        annual_fee_rate=0.005,
    )
    t0 = time.perf_counter()
    scan = run_sensitivity_scan(cfg)
    elapsed = time.perf_counter() - t0

    assert isinstance(scan, SensitivityScanResult)
    assert 0.0 <= scan.baseline_success_probability <= 1.0
    assert len(scan.bars) == 7  # Spend, Principal, Fee, Horizon, Return, Inflation, Volatility
    assert elapsed < 2.0, f"Sensitivity scan took {elapsed:.2f}s (> 2s SLA)"

    # Bars must be sorted descending by impact_spread_pp
    spreads = [b.impact_spread_pp for b in scan.bars]
    assert spreads == sorted(spreads, reverse=True)

    # Lower spending must improve or match survival; higher spending must reduce or match survival
    spend_bar = next(b for b in scan.bars if "Spending" in b.lever)
    assert spend_bar.delta_low_pp >= 0.0
    assert spend_bar.delta_high_pp <= 0.0
    assert spend_bar.impact_spread_pp > 0.0


def test_sensitivity_scan_historical_modes_use_equity_and_block_levers() -> None:
    """Verifies historical bootstrap & rolling modes swap in Equity Allocation / Block Size levers."""
    hist_df = load_historical_data(DATA_CSV)

    boot_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=4_500.0,
        simulation_duration_months=240,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=2_000,
        seed=42,
        equity_weight=0.60,
        bootstrap_block_size_months=12,
    )
    boot_scan = run_sensitivity_scan(boot_cfg, historical_df=hist_df)
    boot_levers = {b.lever for b in boot_scan.bars}
    assert any("Equity" in lbl for lbl in boot_levers)
    assert any("Block" in lbl for lbl in boot_levers)

    roll_cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        monthly_withdrawal=4_500.0,
        simulation_duration_months=240,
        simulation_mode="historical_rolling",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        equity_weight=0.60,
    )
    roll_scan = run_sensitivity_scan(roll_cfg, historical_df=hist_df)
    roll_levers = {b.lever for b in roll_scan.bars}
    assert any("Equity" in lbl for lbl in roll_levers)
    assert not any("Block" in lbl for lbl in roll_levers)


def test_build_annual_ledger_reconciles_with_percentiles_and_exports_csv() -> None:
    """Verifies annual ledger matches monthly percentiles, cash flows, and RFC-4180 CSV export."""
    events = (
        CashFlowEvent("Social Security", "income", 2_000.0, start_month=13, end_month=60),
        CashFlowEvent("Roof Repair", "expense", 12_000.0, start_month=24, end_month=24),
    )
    cfg = SimulationConfig(
        starting_principal=500_000.0,
        monthly_withdrawal=4_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.06,
        volatility_annual=0.10,
        inflation_annual=0.03,
        num_paths=500,
        seed=42,
        cash_flows=events,
    )
    res = run_simulation(cfg)
    rows = build_annual_ledger(cfg, res)

    assert len(rows) == 5
    assert all(isinstance(r, AnnualLedgerRow) for r in rows)
    assert rows[0].year == 1
    assert rows[0].start_balance_p50 == pytest.approx(500_000.0)
    assert rows[-1].end_balance_p50 == pytest.approx(res.median_ending_balance)
    assert rows[-1].end_balance_p10 == pytest.approx(res.percentile_10th_ending_balance)
    assert rows[-1].end_balance_p90 == pytest.approx(res.percentile_90th_ending_balance)

    # Year 1: no SS yet -> planned base = 48k, incomes = 0, expenses = 0
    assert rows[0].planned_base_spending == pytest.approx(48_000.0)
    assert rows[0].scheduled_incomes == pytest.approx(0.0)
    assert rows[0].scheduled_expenses == pytest.approx(0.0)
    assert rows[0].net_planned_withdrawal == pytest.approx(48_000.0)

    # Year 2: 12 * $2k SS income + $12k lump expense -> net = 48k + 12k - 24k = 36k
    assert rows[1].scheduled_incomes == pytest.approx(24_000.0)
    assert rows[1].scheduled_expenses == pytest.approx(12_000.0)
    assert rows[1].net_planned_withdrawal == pytest.approx(36_000.0)

    # CSV export is parseable and has header + 5 rows
    csv_text = ledger_to_csv(rows)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 5
    assert parsed[0]["year"] == "1"
    assert float(parsed[-1]["end_balance_p50"]) == pytest.approx(
        res.median_ending_balance, rel=1e-3
    )
