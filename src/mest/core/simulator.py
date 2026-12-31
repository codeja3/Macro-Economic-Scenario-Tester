"""Vectorized Monte Carlo and decumulation simulation engine using Polars.

This module implements the mathematical decumulation stress-testing engine
supporting stochastic (lognormal), circular historical block bootstrap, and
historical rolling cohort simulation modes with real-return inflation deflation.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
import polars as pl

SimulationMode = Literal["stochastic", "historical_bootstrap", "historical_rolling"]


def _require_float(value: Any, metric_name: str) -> float:
    """Safely extracts a finite Python float from a Polars scalar aggregation."""
    if not isinstance(value, (int, float)):
        raise TypeError(f"Failed to compute numeric metric '{metric_name}': got {value!r}")
    return float(value)


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration parameters for the decumulation simulation."""

    starting_principal: float
    bridge_duration_months: int
    bridge_monthly_withdrawal: float
    post_bridge_monthly_withdrawal: float
    simulation_duration_months: int            # Range: 60 - 360
    simulation_mode: SimulationMode
    mean_return_annual: float                  # Arithmetic nominal annual mean (stochastic mode)
    volatility_annual: float                   # Annual volatility (stochastic mode)
    inflation_annual: float                    # Annual inflation rate (stochastic mode)
    seed: int = 42
    num_paths: int = 10000
    equity_weight: float = 0.60
    bootstrap_block_size_months: int = 12

    def _validate_finiteness(self) -> None:
        """Ensures all floating-point parameters are finite numbers."""
        float_fields = {
            "starting_principal": self.starting_principal,
            "bridge_monthly_withdrawal": self.bridge_monthly_withdrawal,
            "post_bridge_monthly_withdrawal": self.post_bridge_monthly_withdrawal,
            "mean_return_annual": self.mean_return_annual,
            "volatility_annual": self.volatility_annual,
            "inflation_annual": self.inflation_annual,
            "equity_weight": self.equity_weight,
        }
        for name, val in float_fields.items():
            if not math.isfinite(val):
                raise ValueError(f"Parameter '{name}' must be finite, got {val}.")

    def _validate_macro_bounds(self) -> None:
        """Validates economic rate, weight, and block-size constraints."""
        if self.volatility_annual < 0.0:
            raise ValueError("Annual volatility must be non-negative.")
        if self.mean_return_annual <= -1.0:
            raise ValueError("Mean annual return must be > -1.0.")
        if self.inflation_annual <= -1.0:
            raise ValueError("Annual inflation must be > -1.0.")
        if self.equity_weight < 0.0 or self.equity_weight > 1.0:
            raise ValueError("Equity weight must be between 0.0 and 1.0.")
        if self.bootstrap_block_size_months < 1 or self.bootstrap_block_size_months > 60:
            raise ValueError("Bootstrap block size must be between 1 and 60 months.")

    def __post_init__(self) -> None:
        """Validates configuration invariants immediately on construction."""
        self._validate_finiteness()
        if self.simulation_duration_months < 60 or self.simulation_duration_months > 360:
            raise ValueError("Simulation duration must be between 60 and 360 months.")
        if self.simulation_mode not in ("stochastic", "historical_bootstrap", "historical_rolling"):
            raise ValueError(f"Unknown simulation mode: {self.simulation_mode}")
        if self.starting_principal < 0.0:
            raise ValueError("Starting principal must be non-negative.")
        if self.bridge_monthly_withdrawal < 0.0 or self.post_bridge_monthly_withdrawal < 0.0:
            raise ValueError("Monthly withdrawals must be non-negative.")
        if (
            self.bridge_duration_months < 0
            or self.bridge_duration_months > self.simulation_duration_months
        ):
            raise ValueError(
                "Bridge duration must be between 0 and simulation_duration_months."
            )
        if self.num_paths < 1:
            raise ValueError("Number of paths must be at least 1.")
        self._validate_macro_bounds()


@dataclass(frozen=True)
class SimulationResults:
    """Result metrics from the decumulation simulation."""

    success_probability: float                  # Fraction [0, 1] of paths ending > 0
    median_ending_balance: float
    percentile_10th_ending_balance: float       # Worst 10% outcome
    percentile_90th_ending_balance: float       # Best 10% outcome
    average_failure_month: float                # Average first month hitting 0 (failed paths only)
    monthly_paths: dict[str, list[float]]       # First <=100 paths + "month" for UI rendering
    monthly_percentiles: dict[str, list[float]] = field(default_factory=dict)
    worst_cohort_start_date: str | None = None
    best_cohort_start_date: str | None = None
    num_evaluated_paths: int = 0


def _validate_historical_df(
    historical_df: pl.DataFrame, require_date: bool = False
) -> None:
    """Validates historical DataFrame schema, completeness, and numeric bounds.

    Args:
        historical_df: Historical regimes Polars DataFrame.
        require_date: Whether the 'date' column is required (for rolling cohorts).

    Raises:
        ValueError: If required columns are missing, frame is empty, or values
            contain nulls, non-finite numbers, or entries <= -1.0.
    """
    required_cols = {"sp500_tr_return", "cpi_index", "treasury_10yr_yield"}
    if require_date:
        required_cols.add("date")
    missing = required_cols - set(historical_df.columns)
    if missing:
        raise ValueError(f"Historical data is missing required columns: {missing}")

    if historical_df.height == 0:
        raise ValueError("Historical data DataFrame must not be empty.")

    for col in ("sp500_tr_return", "cpi_index", "treasury_10yr_yield"):
        series = historical_df[col]
        if series.null_count() > 0:
            raise ValueError(f"Historical data column '{col}' contains null values.")
        if not bool(series.is_finite().all()):
            raise ValueError(
                f"Historical data column '{col}' contains non-finite values."
            )
        if not bool((series > -1.0).all()):
            raise ValueError(
                f"Historical data column '{col}' must contain values > -1.0."
            )


def _compute_historical_real_returns(
    historical_df: pl.DataFrame, equity_weight: float
) -> np.ndarray[Any, Any]:
    """Computes paired monthly real portfolio returns from historical data."""
    treasury_annual = historical_df["treasury_10yr_yield"].to_numpy()
    treasury_monthly = (1.0 + treasury_annual) ** (1.0 / 12.0) - 1.0
    sp500_monthly = historical_df["sp500_tr_return"].to_numpy()
    cpi_monthly = historical_df["cpi_index"].to_numpy()

    combined_nominal = (
        equity_weight * sp500_monthly + (1.0 - equity_weight) * treasury_monthly
    )
    return np.asarray((1.0 + combined_nominal) / (1.0 + cpi_monthly) - 1.0, dtype=np.float64)


def compute_historical_regime_stats(
    historical_df: pl.DataFrame, equity_weight: float = 0.60
) -> tuple[float, float, float]:
    """Computes empirical annualized return, volatility, and inflation from historical data.

    Args:
        historical_df: Validated Polars DataFrame with S&P 500, CPI, and Treasury data.
        equity_weight: Portfolio allocation weight to S&P 500 equities (0.0 to 1.0).

    Returns:
        Tuple of (annualized_mean_return, annualized_volatility, annualized_inflation).

    Raises:
        ValueError: If equity_weight is invalid or historical_df fails validation.
    """
    if not math.isfinite(equity_weight) or equity_weight < 0.0 or equity_weight > 1.0:
        raise ValueError("Equity weight must be between 0.0 and 1.0.")
    _validate_historical_df(historical_df)

    treasury_annual = historical_df["treasury_10yr_yield"].to_numpy()
    treasury_monthly = (1.0 + treasury_annual) ** (1.0 / 12.0) - 1.0
    sp500_monthly = historical_df["sp500_tr_return"].to_numpy()
    cpi_monthly = historical_df["cpi_index"].to_numpy()

    portfolio_monthly = equity_weight * sp500_monthly + (1.0 - equity_weight) * treasury_monthly
    mean_monthly = float(np.mean(portfolio_monthly))
    vol_monthly = float(np.std(portfolio_monthly, ddof=1)) if len(portfolio_monthly) > 1 else 0.0
    cpi_mean_monthly = float(np.mean(cpi_monthly))

    ann_return = (1.0 + mean_monthly) ** 12.0 - 1.0
    ann_vol = vol_monthly * (12.0 ** 0.5)
    ann_inflation = (1.0 + cpi_mean_monthly) ** 12.0 - 1.0
    return ann_return, ann_vol, ann_inflation


def _build_return_matrix(
    config: SimulationConfig, historical_df: pl.DataFrame | None
) -> tuple[np.ndarray[Any, Any], list[str] | None]:
    """Generates contiguous (M, N) real monthly return matrix and optional cohort start dates."""
    m = config.simulation_duration_months
    n = config.num_paths
    rng = np.random.default_rng(config.seed)

    if config.simulation_mode == "stochastic":
        vol_monthly = config.volatility_annual / (12.0 ** 0.5)
        mean_monthly = (
            math.log1p(config.mean_return_annual) - 0.5 * config.volatility_annual ** 2
        ) / 12.0
        returns = rng.normal(loc=mean_monthly, scale=vol_monthly, size=(m, n))
        inflation_monthly = (1.0 + config.inflation_annual) ** (1.0 / 12.0) - 1.0
        np.exp(returns, out=returns)
        returns /= 1.0 + inflation_monthly
        returns -= 1.0
        return returns, None

    if historical_df is None:
        raise ValueError(
            f"Historical data DataFrame must be provided for {config.simulation_mode} mode."
        )

    if config.simulation_mode == "historical_bootstrap":
        _validate_historical_df(historical_df)
        real_hist = _compute_historical_real_returns(historical_df, config.equity_weight)
        hist_len = len(real_hist)
        block_size = config.bootstrap_block_size_months
        if block_size == 1:
            indices = rng.integers(0, hist_len, size=(m, n))
            return np.ascontiguousarray(real_hist[indices]), None

        num_blocks = math.ceil(m / block_size)
        starts = rng.integers(0, hist_len, size=(num_blocks, n))
        block_indices = (
            starts[:, None, :] + np.arange(block_size)[None, :, None]
        ) % hist_len
        flat_indices = block_indices.reshape(num_blocks * block_size, n)[:m]
        return np.ascontiguousarray(real_hist[flat_indices]), None

    # historical_rolling: evaluate every contiguous M-month historical cohort
    _validate_historical_df(historical_df, require_date=True)
    if historical_df.height < m:
        raise ValueError(
            f"Historical data must contain at least {m} months for historical_rolling mode, "
            f"got {historical_df.height}."
        )
    real_hist = _compute_historical_real_returns(historical_df, config.equity_weight)
    num_cohorts = historical_df.height - m + 1
    row_indices = np.arange(m)[:, None] + np.arange(num_cohorts)[None, :]
    cohort_dates = [str(d) for d in historical_df["date"].head(num_cohorts).to_list()]
    return np.ascontiguousarray(real_hist[row_indices]), cohort_dates


def _compute_monthly_percentiles(df: pl.DataFrame, m: int) -> dict[str, list[float]]:
    """Computes P10/P25/P50/P75/P90 balance trajectories across all paths in Polars."""
    month_cols = [f"month_{t}" for t in range(m + 1)]
    pct_p10 = df.select([pl.col(c).quantile(0.10) for c in month_cols]).row(0)
    pct_p25 = df.select([pl.col(c).quantile(0.25) for c in month_cols]).row(0)
    pct_p50 = df.select([pl.col(c).median() for c in month_cols]).row(0)
    pct_p75 = df.select([pl.col(c).quantile(0.75) for c in month_cols]).row(0)
    pct_p90 = df.select([pl.col(c).quantile(0.90) for c in month_cols]).row(0)
    return {
        "month": [float(t) for t in range(m + 1)],
        "p10": [_require_float(v, "p10") for v in pct_p10],
        "p25": [_require_float(v, "p25") for v in pct_p25],
        "p50": [_require_float(v, "p50") for v in pct_p50],
        "p75": [_require_float(v, "p75") for v in pct_p75],
        "p90": [_require_float(v, "p90") for v in pct_p90],
    }


def run_simulation(
    config: SimulationConfig, historical_df: pl.DataFrame | None = None
) -> SimulationResults:
    """Executes the decumulation simulation based on the provided configuration.

    Args:
        config: Simulation parameters.
        historical_df: Optional Polars DataFrame containing historical returns
            (required for "historical_bootstrap" and "historical_rolling" modes).

    Returns:
        SimulationResults containing statistical metrics, percentiles, and sample paths.

    Raises:
        ValueError: If configuration constraints are violated or historical data
            is missing/insufficient in historical modes.
    """
    m = config.simulation_duration_months
    returns, cohort_dates = _build_return_matrix(config, historical_df)
    n = int(returns.shape[1])

    data_dict: dict[str, Any] = {
        "path_id": np.arange(n, dtype=np.int64),
        "month_0": np.full(n, config.starting_principal, dtype=np.float64),
    }
    for t in range(1, m + 1):
        data_dict[f"return_{t}"] = returns[t - 1]

    df = pl.DataFrame(data_dict)

    for t in range(1, m + 1):
        w_t = (
            config.bridge_monthly_withdrawal
            if t <= config.bridge_duration_months
            else config.post_bridge_monthly_withdrawal
        )
        df = df.with_columns(
            pl.max_horizontal(
                (pl.col(f"month_{t - 1}") - w_t) * (1.0 + pl.col(f"return_{t}")),
                0.0,
            ).alias(f"month_{t}")
        )

    ending_balances = df[f"month_{m}"]
    success_probability = _require_float((ending_balances > 0.0).mean(), "success_probability")
    median_ending_balance = _require_float(ending_balances.median(), "median_ending_balance")
    percentile_10th_ending_balance = _require_float(
        ending_balances.quantile(0.10), "percentile_10th_ending_balance"
    )
    percentile_90th_ending_balance = _require_float(
        ending_balances.quantile(0.90), "percentile_90th_ending_balance"
    )

    failure_exprs = [
        pl.when(pl.col(f"month_{t}") == 0.0)
        .then(pl.lit(t))
        .otherwise(None)
        .alias(f"fail_{t}")
        for t in range(1, m + 1)
    ]
    df_first_fail = df.select(failure_exprs).select(
        pl.min_horizontal(pl.all()).alias("first_fail_month")
    )
    failed_paths = df_first_fail.filter(pl.col("first_fail_month").is_not_null())
    if failed_paths.height > 0:
        average_failure_month = _require_float(
            failed_paths["first_fail_month"].mean(), "average_failure_month"
        )
    else:
        average_failure_month = 0.0

    worst_cohort_start: str | None = None
    best_cohort_start: str | None = None
    if cohort_dates is not None and n > 0:
        end_list = ending_balances.to_list()
        fail_list = df_first_fail["first_fail_month"].to_list()
        worst_idx = min(
            range(n),
            key=lambda i: (end_list[i], fail_list[i] if fail_list[i] is not None else m + 1),
        )
        best_idx = max(range(n), key=lambda i: end_list[i])
        worst_cohort_start = cohort_dates[worst_idx]
        best_cohort_start = cohort_dates[best_idx]

    monthly_percentiles = _compute_monthly_percentiles(df, m)

    num_visualized_paths = min(n, 100)
    month_cols = [f"month_{t}" for t in range(m + 1)]
    paths_subset = df.head(num_visualized_paths).select(month_cols)
    transposed = paths_subset.transpose(
        column_names=[f"path_{i}" for i in range(num_visualized_paths)]
    ).with_columns(pl.Series("month", list(range(m + 1))))
    monthly_paths = transposed.to_dict(as_series=False)

    return SimulationResults(
        success_probability=success_probability,
        median_ending_balance=median_ending_balance,
        percentile_10th_ending_balance=percentile_10th_ending_balance,
        percentile_90th_ending_balance=percentile_90th_ending_balance,
        average_failure_month=average_failure_month,
        monthly_paths=monthly_paths,
        monthly_percentiles=monthly_percentiles,
        worst_cohort_start_date=worst_cohort_start,
        best_cohort_start_date=best_cohort_start,
        num_evaluated_paths=n,
    )
