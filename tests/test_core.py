"""Unit tests for the core data engine of MEST."""

import math
from pathlib import Path
import socket
import time
import tracemalloc

import polars as pl
import pytest

from mest.core.data_loader import DataLoaderError, load_historical_data
from mest.core.simulator import (
    SimulationConfig,
    compute_historical_regime_stats,
    run_simulation,
)
from mest.core.solver import SolverResult, solve_safe_bridge_withdrawal


def test_load_historical_data_success(temp_csv_files: dict[str, Path]) -> None:
    """Verifies that a valid CSV is loaded into a Polars DataFrame successfully."""
    valid_path = temp_csv_files["valid"]
    df = load_historical_data(valid_path)

    # Check it is a Polars DataFrame
    assert isinstance(df, pl.DataFrame)

    # Check shape
    assert df.height == 3
    assert df.width == 4

    # Check columns
    expected_cols = ["date", "sp500_tr_return", "cpi_index", "treasury_10yr_yield"]
    assert df.columns == expected_cols

    # Check datatypes
    assert df.schema["date"] == pl.String
    assert df.schema["sp500_tr_return"] == pl.Float64
    assert df.schema["cpi_index"] == pl.Float64
    assert df.schema["treasury_10yr_yield"] == pl.Float64


def test_load_historical_data_file_not_found() -> None:
    """Verifies that a non-existent file raises DataLoaderError."""
    non_existent = Path("does_not_exist_at_all.csv")
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(non_existent)
    assert "not found" in str(exc_info.value).lower()


def test_load_historical_data_missing_columns(temp_csv_files: dict[str, Path]) -> None:
    """Verifies that a CSV missing required columns raises DataLoaderError."""
    invalid_path = temp_csv_files["invalid_cols"]
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(invalid_path)
    assert "missing columns" in str(exc_info.value).lower()


def test_load_historical_data_invalid_types(temp_csv_files: dict[str, Path]) -> None:
    """Verifies that a CSV with invalid non-numeric types raises DataLoaderError."""
    invalid_path = temp_csv_files["invalid_types"]
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(invalid_path)
    assert "invalid data types" in str(exc_info.value).lower()


def test_load_historical_data_corrupt_file(tmp_path: Path) -> None:
    """Verifies that a completely corrupt or unreadable file raises DataLoaderError."""
    corrupt_file = tmp_path / "corrupt.csv"
    corrupt_file.write_bytes(b"\x00\xff\x00\xff\r\n\xff\xff")
    with pytest.raises(DataLoaderError):
        load_historical_data(corrupt_file)


def test_load_historical_data_invalid_date_type(tmp_path: Path) -> None:
    """Verifies that if date is non-string (e.g. numeric), it raises DataLoaderError."""
    invalid_file = tmp_path / "invalid_date.csv"
    # Write date as numeric float which will be parsed as float, not string
    invalid_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928,0.012,-0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(invalid_file)
    assert "must be string" in str(exc_info.value).lower()


def test_load_historical_data_empty_csv(tmp_path: Path) -> None:
    """Verifies that a header-only CSV raises DataLoaderError."""
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("date,sp500_tr_return,cpi_index,treasury_10yr_yield\n")
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(empty_file)
    assert "empty" in str(exc_info.value).lower()


def test_load_historical_data_null_values(tmp_path: Path) -> None:
    """Verifies that null cells in required columns raise DataLoaderError."""
    null_file = tmp_path / "nulls.csv"
    null_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-01-01,,0.001,0.035\n"
        "1928-02-01,0.012,0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(null_file)
    assert "null" in str(exc_info.value).lower()


def test_load_historical_data_non_finite_values(tmp_path: Path) -> None:
    """Verifies that NaN or Inf values raise DataLoaderError."""
    nan_file = tmp_path / "nan.csv"
    nan_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-01-01,NaN,0.001,0.035\n"
        "1928-02-01,0.012,0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(nan_file)
    assert "finite" in str(exc_info.value).lower()

    inf_file = tmp_path / "inf.csv"
    inf_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-01-01,inf,0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(inf_file)
    assert "finite" in str(exc_info.value).lower()


def test_load_historical_data_invalid_date_format(tmp_path: Path) -> None:
    """Verifies that non-ISO dates raise DataLoaderError."""
    bad_date = tmp_path / "bad_date.csv"
    bad_date.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "not-a-date,0.012,-0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(bad_date)
    assert "date" in str(exc_info.value).lower()


def test_load_historical_data_duplicate_and_unsorted_dates(tmp_path: Path) -> None:
    """Verifies that duplicate or out-of-order dates raise DataLoaderError."""
    dup_file = tmp_path / "dup.csv"
    dup_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-01-01,0.012,-0.001,0.035\n"
        "1928-01-01,0.008,0.002,0.036\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(dup_file)
    assert "duplicate" in str(exc_info.value).lower()

    unsorted_file = tmp_path / "unsorted.csv"
    unsorted_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-02-01,0.008,0.002,0.036\n"
        "1928-01-01,0.012,-0.001,0.035\n"
    )
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(unsorted_file)
    assert "sorted" in str(exc_info.value).lower()


def test_load_historical_data_out_of_bounds_values(tmp_path: Path) -> None:
    """Verifies that returns, CPI, or yields <= -1.0 raise DataLoaderError."""
    for col_vals in [
        "1928-01-01,-1.0,0.001,0.035\n",
        "1928-01-01,0.01,-1.0,0.035\n",
        "1928-01-01,0.01,0.001,-1.05\n",
    ]:
        bad_file = tmp_path / "oob.csv"
        bad_file.write_text(
            "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n" + col_vals
        )
        with pytest.raises(DataLoaderError) as exc_info:
            load_historical_data(bad_file)
        assert "-1.0" in str(exc_info.value)


def test_load_historical_data_integer_columns_coerced(tmp_path: Path) -> None:
    """Verifies that integer numeric CSV values are safely cast to Float64."""
    int_file = tmp_path / "ints.csv"
    int_file.write_text(
        "date,sp500_tr_return,cpi_index,treasury_10yr_yield\n"
        "1928-01-01,0,0,0\n"
    )
    df = load_historical_data(int_file)
    assert df.schema["sp500_tr_return"] == pl.Float64
    assert df.schema["cpi_index"] == pl.Float64
    assert df.schema["treasury_10yr_yield"] == pl.Float64


def test_load_historical_data_preserves_exception_cause(tmp_path: Path) -> None:
    """Verifies that read_csv errors preserve exception chaining (__cause__)."""
    corrupt_file = tmp_path / "corrupt_chain.csv"
    corrupt_file.write_bytes(b"\x00\xff\x00\xff\r\n\xff\xff")
    with pytest.raises(DataLoaderError) as exc_info:
        load_historical_data(corrupt_file)
    assert exc_info.value.__cause__ is not None


def test_simulation_zero_withdrawals() -> None:
    """Validate that success rates are exactly 100% if withdrawals are $0."""
    config = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    results = run_simulation(config)
    assert results.success_probability == 1.0
    assert results.percentile_10th_ending_balance > 0.0
    assert results.average_failure_month == 0.0  # No failures


def test_simulation_immediate_depletion() -> None:
    """Check that success rate is 0% if withdrawals exceed starting principal on month 1."""
    config = SimulationConfig(
        starting_principal=10000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=15000.0,  # Exceeds principal
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=100,
        seed=42
    )
    results = run_simulation(config)
    assert results.success_probability == 0.0
    assert results.average_failure_month == 1.0
    assert results.median_ending_balance == 0.0


def test_simulation_determinism() -> None:
    """Verifies that the stochastic simulation is deterministic with the same seed."""
    config1 = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=1000.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=500,
        seed=123
    )
    config2 = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=1000.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=500,
        seed=123
    )
    results1 = run_simulation(config1)
    results2 = run_simulation(config2)

    assert results1.success_probability == results2.success_probability
    assert results1.median_ending_balance == results2.median_ending_balance
    assert results1.percentile_10th_ending_balance == results2.percentile_10th_ending_balance
    assert results1.percentile_90th_ending_balance == results2.percentile_90th_ending_balance
    assert results1.average_failure_month == results2.average_failure_month


def test_simulation_historical_bootstrap() -> None:
    """Verifies that the historical bootstrap mode works with provided historical data."""
    # Create simple mock historical data
    mock_hist = pl.DataFrame({
        "date": ["2000-01-01", "2000-02-01", "2000-03-01"],
        "sp500_tr_return": [0.02, -0.01, 0.0],
        "cpi_index": [0.002, 0.003, 0.001],
        "treasury_10yr_yield": [0.05, 0.05, 0.05]
    })

    config = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=3,
        bridge_monthly_withdrawal=1000.0,
        post_bridge_monthly_withdrawal=1000.0,
        simulation_duration_months=60,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=100,
        seed=42
    )

    results = run_simulation(config, historical_df=mock_hist)
    assert 0.0 <= results.success_probability <= 1.0
    assert len(results.monthly_paths) > 0

    # If historical_df is missing in bootstrap mode, it should raise ValueError
    with pytest.raises(ValueError) as exc_info:
        run_simulation(config, historical_df=None)
    assert "historical data" in str(exc_info.value).lower()


def test_simulation_invalid_duration() -> None:
    """Verifies that simulation duration out of bounds raises ValueError."""
    with pytest.raises(ValueError) as exc_info:
        SimulationConfig(
            starting_principal=100000.0,
            bridge_duration_months=12,
            bridge_monthly_withdrawal=1000.0,
            post_bridge_monthly_withdrawal=500.0,
            simulation_duration_months=12,  # Too low
            simulation_mode="stochastic",
            mean_return_annual=0.07,
            volatility_annual=0.15,
            inflation_annual=0.03,
        )
    assert "duration must be between" in str(exc_info.value).lower()

    with pytest.raises(ValueError) as exc_info:
        SimulationConfig(
            starting_principal=100000.0,
            bridge_duration_months=12,
            bridge_monthly_withdrawal=1000.0,
            post_bridge_monthly_withdrawal=500.0,
            simulation_duration_months=400,  # Too high
            simulation_mode="stochastic",
            mean_return_annual=0.07,
            volatility_annual=0.15,
            inflation_annual=0.03,
        )
    assert "duration must be between" in str(exc_info.value).lower()


def test_simulation_invalid_mode() -> None:
    """Verifies that an unknown simulation mode raises ValueError."""
    with pytest.raises(ValueError) as exc_info:
        SimulationConfig(
            starting_principal=100000.0,
            bridge_duration_months=12,
            bridge_monthly_withdrawal=1000.0,
            post_bridge_monthly_withdrawal=500.0,
            simulation_duration_months=120,
            simulation_mode="invalid_mode_here",  # type: ignore[arg-type]
            mean_return_annual=0.07,
            volatility_annual=0.15,
            inflation_annual=0.03,
        )
    assert "unknown simulation mode" in str(exc_info.value).lower()


def test_simulation_config_fail_fast_validation() -> None:
    """Verifies SimulationConfig rejects negative, out-of-range, and non-finite inputs."""
    base: dict[str, object] = {
        "starting_principal": 100000.0,
        "bridge_duration_months": 12,
        "bridge_monthly_withdrawal": 1000.0,
        "post_bridge_monthly_withdrawal": 500.0,
        "simulation_duration_months": 120,
        "simulation_mode": "stochastic",
        "mean_return_annual": 0.07,
        "volatility_annual": 0.15,
        "inflation_annual": 0.03,
        "num_paths": 100,
    }
    invalid_overrides: list[dict[str, object]] = [
        {"starting_principal": -1.0},
        {"bridge_monthly_withdrawal": -10.0},
        {"post_bridge_monthly_withdrawal": -10.0},
        {"bridge_duration_months": -1},
        {"bridge_duration_months": 121},
        {"num_paths": 0},
        {"num_paths": -5},
        {"volatility_annual": -0.05},
        {"mean_return_annual": -1.0},
        {"inflation_annual": -1.0},
        {"mean_return_annual": float("nan")},
        {"volatility_annual": float("inf")},
        {"starting_principal": float("nan")},
    ]
    for override in invalid_overrides:
        params = {**base, **override}
        with pytest.raises(ValueError):
            SimulationConfig(**params)  # type: ignore[arg-type]


def test_simulation_bootstrap_rejects_empty_and_corrupt_df() -> None:
    """Verifies bootstrap mode rejects empty, null, NaN, and <= -1.0 historical data."""
    cfg = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=1000.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=60,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10,
    )
    empty_df = pl.DataFrame(
        schema={
            "date": pl.String,
            "sp500_tr_return": pl.Float64,
            "cpi_index": pl.Float64,
            "treasury_10yr_yield": pl.Float64,
        }
    )
    with pytest.raises(ValueError, match="empty"):
        run_simulation(cfg, historical_df=empty_df)

    null_df = pl.DataFrame(
        {
            "date": ["2000-01-01"],
            "sp500_tr_return": [None],
            "cpi_index": [0.001],
            "treasury_10yr_yield": [0.04],
        },
        schema={
            "date": pl.String,
            "sp500_tr_return": pl.Float64,
            "cpi_index": pl.Float64,
            "treasury_10yr_yield": pl.Float64,
        },
    )
    with pytest.raises(ValueError, match="null"):
        run_simulation(cfg, historical_df=null_df)

    nan_df = pl.DataFrame(
        {
            "date": ["2000-01-01"],
            "sp500_tr_return": [float("nan")],
            "cpi_index": [0.001],
            "treasury_10yr_yield": [0.04],
        }
    )
    with pytest.raises(ValueError, match="finite"):
        run_simulation(cfg, historical_df=nan_df)

    oob_df = pl.DataFrame(
        {
            "date": ["2000-01-01"],
            "sp500_tr_return": [0.01],
            "cpi_index": [0.001],
            "treasury_10yr_yield": [-1.05],
        }
    )
    with pytest.raises(ValueError, match=r"-1\.0"):
        run_simulation(cfg, historical_df=oob_df)


def test_simulation_bootstrap_missing_cols() -> None:
    """Verifies that bootstrap mode raises ValueError if historical columns are missing."""
    mock_bad_cols = pl.DataFrame({
        "date": ["2000-01-01"],
        "some_random_column": [1.0]
    })
    config = SimulationConfig(
        starting_principal=100000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=1000.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=120,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0
    )
    with pytest.raises(ValueError) as exc_info:
        run_simulation(config, historical_df=mock_bad_cols)
    assert "missing required columns" in str(exc_info.value).lower()


def test_simulation_stochastic_unbiased_arithmetic_mean() -> None:
    """Verifies stochastic lognormal drift produces exact arithmetic mean return."""
    # Zero volatility & zero inflation over 60 months (5 years) at 10% annual return
    # must compound to exactly principal * (1.10 ** 5) = 161,051.00 (not exp(0.5) = 164,872.13).
    cfg_zero_vol = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.10,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10,
        seed=42,
    )
    res_zero_vol = run_simulation(cfg_zero_vol)
    expected_5yr = 100_000.0 * (1.10 ** 5)
    assert res_zero_vol.median_ending_balance == pytest.approx(expected_5yr, rel=1e-9)

    # With 15% volatility, theoretical lognormal median after 5 years is:
    # S_0 * exp(5 * (ln(1 + 0.15) - 0.5 * 0.15^2))
    cfg_vol = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.15,
        volatility_annual=0.15,
        inflation_annual=0.0,
        num_paths=20_000,
        seed=42,
    )
    res_vol = run_simulation(cfg_vol)
    expected_median = 100_000.0 * math.exp(5.0 * (math.log1p(0.15) - 0.5 * (0.15 ** 2)))
    assert res_vol.median_ending_balance == pytest.approx(expected_median, rel=0.015)


def test_simulation_stochastic_inflation_real_deflation() -> None:
    """Verifies inflation_annual deflates stochastic returns to real purchasing power."""
    # When nominal return == inflation with 0 volatility and 0 withdrawals, real return is 0%.
    cfg_flat = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.0,
        inflation_annual=0.07,
        num_paths=10,
        seed=42,
    )
    res_flat = run_simulation(cfg_flat)
    assert res_flat.median_ending_balance == pytest.approx(100_000.0, rel=1e-9)

    # Higher inflation must strictly reduce real ending balance with positive withdrawals.
    cfg_low_inf = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.00,
        num_paths=500,
        seed=42,
    )
    cfg_high_inf = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=120,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.08,
        num_paths=500,
        seed=42,
    )
    res_low = run_simulation(cfg_low_inf)
    res_high = run_simulation(cfg_high_inf)
    assert res_high.median_ending_balance < res_low.median_ending_balance
    assert res_high.success_probability <= res_low.success_probability


def test_simulation_bootstrap_cpi_deflation_and_equity_weight() -> None:
    """Verifies historical bootstrap uses cpi_index deflation and configurable equity_weight."""
    hist = pl.DataFrame(
        {
            "date": ["2000-01-01"],
            "sp500_tr_return": [0.02],
            "cpi_index": [0.01],
            "treasury_10yr_yield": [0.0],
        }
    )

    cfg_100_eq = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10,
        seed=42,
        equity_weight=1.0,
    )
    res_eq = run_simulation(cfg_100_eq, historical_df=hist)
    assert res_eq.median_ending_balance == pytest.approx(
        100_000.0 * ((1.02 / 1.01) ** 60), rel=1e-9
    )

    cfg_0_eq = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=10,
        seed=42,
        equity_weight=0.0,
    )
    res_bond = run_simulation(cfg_0_eq, historical_df=hist)
    assert res_bond.median_ending_balance == pytest.approx(
        100_000.0 * ((1.00 / 1.01) ** 60), rel=1e-9
    )

    # Invalid equity_weight rejected
    for bad_w in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            SimulationConfig(
                starting_principal=100_000.0,
                bridge_duration_months=12,
                bridge_monthly_withdrawal=0.0,
                post_bridge_monthly_withdrawal=0.0,
                simulation_duration_months=60,
                simulation_mode="historical_bootstrap",
                mean_return_annual=0.0,
                volatility_annual=0.0,
                inflation_annual=0.0,
                equity_weight=bad_w,
            )


def test_compute_historical_regime_stats() -> None:
    """Verifies empirical annualized return, volatility, and inflation calculation."""
    hist = pl.DataFrame(
        {
            "date": ["2000-01-01", "2000-02-01", "2000-03-01", "2000-04-01"],
            "sp500_tr_return": [0.01, -0.01, 0.02, 0.00],
            "cpi_index": [0.002, 0.002, 0.002, 0.002],
            "treasury_10yr_yield": [0.04, 0.04, 0.04, 0.04],
        }
    )
    ann_ret, ann_vol, ann_inf = compute_historical_regime_stats(hist, equity_weight=0.60)
    assert ann_ret > 0.0
    assert ann_vol > 0.0
    assert ann_inf == pytest.approx((1.002 ** 12) - 1.0, rel=1e-6)


def test_simulation_performance_and_memory_budget() -> None:
    """Verifies 10k x 360 simulation meets < 2s SLA without Python list heap churn."""
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=6_000.0,
        post_bridge_monthly_withdrawal=4_000.0,
        simulation_duration_months=360,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=10_000,
        seed=42,
    )
    t0 = time.perf_counter()
    res = run_simulation(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert 0.0 <= res.success_probability <= 1.0

    tracemalloc.start()
    run_simulation(cfg)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Passing NumPy arrays directly to Polars avoids boxing 3.6M Python floats (~167 MB).
    assert peak_bytes < 40 * 1024 * 1024


def test_offline_dns_resolution_is_blocked() -> None:
    """Verifies the offline test fixture blocks both sockets and DNS lookups."""
    with pytest.raises(RuntimeError, match="blocked"):
        socket.getaddrinfo("example.com", 80)


def test_simulation_block_bootstrap_validation_and_behavior() -> None:
    """Verifies bootstrap_block_size_months bounds and circular block sampling."""
    for bad_block in (0, -6, 61):
        with pytest.raises(ValueError, match="block"):
            SimulationConfig(
                starting_principal=100_000.0,
                bridge_duration_months=12,
                bridge_monthly_withdrawal=500.0,
                post_bridge_monthly_withdrawal=500.0,
                simulation_duration_months=60,
                simulation_mode="historical_bootstrap",
                mean_return_annual=0.0,
                volatility_annual=0.0,
                inflation_annual=0.0,
                num_paths=50,
                bootstrap_block_size_months=bad_block,
            )

    hist = pl.DataFrame(
        {
            "date": [f"2000-{(i % 12) + 1:02d}-01" for i in range(24)],
            "sp500_tr_return": [0.02 if i < 12 else -0.01 for i in range(24)],
            "cpi_index": [0.002] * 24,
            "treasury_10yr_yield": [0.04] * 24,
        }
    )
    cfg = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=500.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=60,
        simulation_mode="historical_bootstrap",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=200,
        seed=42,
        bootstrap_block_size_months=12,
    )
    res = run_simulation(cfg, historical_df=hist)
    assert res.num_evaluated_paths == 200
    assert res.worst_cohort_start_date is None
    assert res.best_cohort_start_date is None
    assert 0.0 <= res.success_probability <= 1.0


def test_simulation_historical_rolling_cohorts_and_extremes() -> None:
    """Verifies historical_rolling evaluates all K = H - M + 1 cohorts and identifies extremes."""
    # Construct 72 months of synthetic data (60-month horizon -> 13 rolling cohorts):
    # First 12 months are a steep crash (-3%/mo), remaining 60 months are a steady boom (+2%/mo).
    # Therefore cohort starting at index 0 ("2000-01-01") must be the worst,
    # and cohort starting at index 12 ("2001-01-01") must be the best.
    dates = [f"{2000 + i // 12}-{(i % 12) + 1:02d}-01" for i in range(72)]
    returns = [-0.03] * 12 + [0.02] * 60
    hist = pl.DataFrame(
        {
            "date": dates,
            "sp500_tr_return": returns,
            "cpi_index": [0.0] * 72,
            "treasury_10yr_yield": [0.0] * 72,
        }
    )

    cfg = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=1_000.0,
        post_bridge_monthly_withdrawal=500.0,
        simulation_duration_months=60,
        simulation_mode="historical_rolling",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        equity_weight=1.0,
    )
    res = run_simulation(cfg, historical_df=hist)
    assert res.num_evaluated_paths == 13
    assert res.worst_cohort_start_date == "2000-01-01"
    assert res.best_cohort_start_date == "2001-01-01"

    # Too-short historical_df must fail fast
    with pytest.raises(ValueError, match="at least"):
        run_simulation(cfg, historical_df=hist.head(30))


def test_simulation_monthly_percentiles_invariants() -> None:
    """Verifies Polars monthly_percentiles (p10..p90) match ending stats and remain ordered."""
    cfg = SimulationConfig(
        starting_principal=500_000.0,
        bridge_duration_months=24,
        bridge_monthly_withdrawal=3_000.0,
        post_bridge_monthly_withdrawal=2_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.15,
        inflation_annual=0.03,
        num_paths=500,
        seed=42,
    )
    res = run_simulation(cfg)
    pct = res.monthly_percentiles
    assert set(pct.keys()) == {"month", "p10", "p25", "p50", "p75", "p90"}
    assert len(pct["month"]) == 61
    assert pct["p50"][0] == pytest.approx(500_000.0)
    assert pct["p10"][-1] == pytest.approx(res.percentile_10th_ending_balance)
    assert pct["p50"][-1] == pytest.approx(res.median_ending_balance)
    assert pct["p90"][-1] == pytest.approx(res.percentile_90th_ending_balance)
    for t in range(61):
        assert pct["p10"][t] <= pct["p25"][t] + 1e-6
        assert pct["p25"][t] <= pct["p50"][t] + 1e-6
        assert pct["p50"][t] <= pct["p75"][t] + 1e-6
        assert pct["p75"][t] <= pct["p90"][t] + 1e-6


def test_solver_exact_deterministic_safe_bridge_withdrawal() -> None:
    """Verifies binary-search solver finds exact safe bridge spend under zero-vol math."""
    cfg = SimulationConfig(
        starting_principal=120_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=5_000.0,
        post_bridge_monthly_withdrawal=0.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.0,
        volatility_annual=0.0,
        inflation_annual=0.0,
        num_paths=50,
        seed=42,
    )
    res = solve_safe_bridge_withdrawal(cfg, target_success=1.0, tolerance=25.0)
    assert isinstance(res, SolverResult)
    assert res.feasible is True
    assert res.achieved_success_probability == 1.0
    assert 9_950.0 <= res.max_bridge_monthly_withdrawal < 10_000.0


def test_solver_stochastic_and_infeasible_and_validation() -> None:
    """Verifies solver on stochastic scenario, infeasible case, and invalid inputs."""
    cfg = SimulationConfig(
        starting_principal=1_000_000.0,
        bridge_duration_months=60,
        bridge_monthly_withdrawal=8_000.0,
        post_bridge_monthly_withdrawal=3_000.0,
        simulation_duration_months=240,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=500,
        seed=42,
    )
    res = solve_safe_bridge_withdrawal(cfg, target_success=0.90, tolerance=100.0)
    assert res.feasible is True
    assert res.achieved_success_probability >= 0.90
    assert res.max_bridge_monthly_withdrawal > 0.0

    # Infeasible when post-bridge alone depletes portfolio
    infeasible_cfg = SimulationConfig(
        starting_principal=100_000.0,
        bridge_duration_months=12,
        bridge_monthly_withdrawal=5_000.0,
        post_bridge_monthly_withdrawal=50_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
        seed=42,
    )
    inf_res = solve_safe_bridge_withdrawal(infeasible_cfg, target_success=0.90)
    assert inf_res.feasible is False
    assert inf_res.max_bridge_monthly_withdrawal == 0.0

    # Invalid solver arguments
    for bad_target in (0.0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            solve_safe_bridge_withdrawal(cfg, target_success=bad_target)
    with pytest.raises(ValueError):
        solve_safe_bridge_withdrawal(cfg, tolerance=0.0)
    with pytest.raises(ValueError):
        solve_safe_bridge_withdrawal(cfg, max_iterations=0)

    zero_bridge_cfg = SimulationConfig(
        starting_principal=500_000.0,
        bridge_duration_months=0,
        bridge_monthly_withdrawal=0.0,
        post_bridge_monthly_withdrawal=2_000.0,
        simulation_duration_months=60,
        simulation_mode="stochastic",
        mean_return_annual=0.07,
        volatility_annual=0.12,
        inflation_annual=0.03,
        num_paths=100,
    )
    with pytest.raises(ValueError, match="bridge_duration_months"):
        solve_safe_bridge_withdrawal(zero_bridge_cfg)
