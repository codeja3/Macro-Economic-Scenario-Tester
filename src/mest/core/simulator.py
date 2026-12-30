"""Vectorized Monte Carlo and decumulation simulation engine using Polars.

This module implements the mathematical decumulation stress-testing engine
supporting both stochastic (lognormal) and historical bootstrap simulation modes.
"""

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
import polars as pl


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
    simulation_mode: Literal["stochastic", "historical_bootstrap"]
    mean_return_annual: float                  # Used in stochastic mode
    volatility_annual: float                   # Used in stochastic mode
    inflation_annual: float                    # Used in stochastic mode
    seed: int = 42
    num_paths: int = 10000
    equity_weight: float = 0.60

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
        """Validates economic rate and weight constraints."""
        if self.volatility_annual < 0.0:
            raise ValueError("Annual volatility must be non-negative.")
        if self.mean_return_annual <= -1.0:
            raise ValueError("Mean annual return must be > -1.0.")
        if self.inflation_annual <= -1.0:
            raise ValueError("Annual inflation must be > -1.0.")
        if self.equity_weight < 0.0 or self.equity_weight > 1.0:
            raise ValueError("Equity weight must be between 0.0 and 1.0.")

    def __post_init__(self) -> None:
        """Validates configuration invariants immediately on construction."""
        self._validate_finiteness()
        if self.simulation_duration_months < 60 or self.simulation_duration_months > 360:
            raise ValueError("Simulation duration must be between 60 and 360 months.")
        if self.simulation_mode not in ("stochastic", "historical_bootstrap"):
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
    success_probability: float                  # Percentage of paths that did not hit 0
    median_ending_balance: float
    percentile_10th_ending_balance: float       # Worst 10% outcome
    percentile_90th_ending_balance: float       # Best 10% outcome
    average_failure_month: float                # Average month at which balance hit 0 (for failed paths only)
    monthly_paths: dict[str, list[float]]       # Polars representation of paths (for UI rendering)


def _validate_historical_df(historical_df: pl.DataFrame) -> None:
    """Validates historical DataFrame schema, completeness, and numeric bounds.

    Args:
        historical_df: Historical regimes Polars DataFrame.

    Raises:
        ValueError: If required columns are missing, frame is empty, or values
            contain nulls, non-finite numbers, or entries <= -1.0.
    """
    required_cols = {"sp500_tr_return", "cpi_index", "treasury_10yr_yield"}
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


def run_simulation(config: SimulationConfig, historical_df: pl.DataFrame | None = None) -> SimulationResults:
    """Executes the decumulation simulation based on the provided configuration.

    Args:
        config: Simulation parameters.
        historical_df: Optional Polars DataFrame containing historical returns
            (required for "historical_bootstrap" mode).

    Returns:
        SimulationResults containing statistical metrics and sample paths.

    Raises:
        ValueError: If configuration constraints are violated or historical data
            is missing in bootstrap mode.
    """
    # Validation of parameters
    if config.simulation_duration_months < 60 or config.simulation_duration_months > 360:
        raise ValueError("Simulation duration must be between 60 and 360 months.")

    # Number of months (M) and paths (N)
    m = config.simulation_duration_months
    n = config.num_paths

    # Generate monthly return matrix of shape (N, M)
    rng = np.random.default_rng(config.seed)

    if config.simulation_mode == "stochastic":
        # Monthly return generation under lognormal assumptions matching arithmetic annual mean:
        # E[prod_{t=1..12}(1 + R_nom,t)] = 1 + mean_return_annual
        vol_monthly = config.volatility_annual / (12.0 ** 0.5)
        mean_monthly = (
            math.log1p(config.mean_return_annual) - 0.5 * config.volatility_annual ** 2
        ) / 12.0

        # Draw nominal log returns (shape (m, n) for contiguous zero-copy month slices)
        # and deflate in-place: R_real = exp(Z) / (1 + pi_m) - 1
        returns = rng.normal(loc=mean_monthly, scale=vol_monthly, size=(m, n))
        inflation_monthly = (1.0 + config.inflation_annual) ** (1.0 / 12.0) - 1.0
        np.exp(returns, out=returns)
        returns /= 1.0 + inflation_monthly
        returns -= 1.0

    elif config.simulation_mode == "historical_bootstrap":
        if historical_df is None:
            raise ValueError("Historical data DataFrame must be provided for historical_bootstrap mode.")

        _validate_historical_df(historical_df)

        # Compute monthly yield from annual 10-Yr Treasury yield:
        # y_monthly = (1 + y_annual) ** (1/12) - 1
        treasury_annual = historical_df["treasury_10yr_yield"].to_numpy()
        treasury_monthly = (1.0 + treasury_annual) ** (1.0 / 12.0) - 1.0
        sp500_monthly = historical_df["sp500_tr_return"].to_numpy()
        cpi_monthly = historical_df["cpi_index"].to_numpy()

        # Combine nominal returns using configured equity/bond weights and deflate by historical CPI
        combined_nominal = (
            config.equity_weight * sp500_monthly
            + (1.0 - config.equity_weight) * treasury_monthly
        )
        combined_real_returns = (1.0 + combined_nominal) / (1.0 + cpi_monthly) - 1.0

        # Sample paired real returns with replacement (shape (m, n) for contiguous month slices)
        indices = rng.choice(len(combined_real_returns), size=(m, n), replace=True)
        returns = combined_real_returns[indices]

    else:
        raise ValueError(f"Unknown simulation mode: {config.simulation_mode}")

    # Build the initial Polars DataFrame directly from NumPy buffers (avoiding Python list boxing)
    data_dict: dict[str, Any] = {
        "path_id": np.arange(n, dtype=np.int64),
        "month_0": np.full(n, config.starting_principal, dtype=np.float64),
    }

    for t in range(1, m + 1):
        data_dict[f"return_{t}"] = returns[t - 1]

    df = pl.DataFrame(data_dict)

    # Iterative simulation of monthly balances
    # Formula: S_t = max(0, (S_{t-1} - W_t) * (1 + R_real,t))
    # Withdrawals occur at the start of the month, real growth is applied to the remainder.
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

    # Extract ending balances (month_M)
    ending_balances = df[f"month_{m}"]

    # Calculate statistics
    success_probability = _require_float((ending_balances > 0.0).mean(), "success_probability")
    median_ending_balance = _require_float(ending_balances.median(), "median_ending_balance")
    percentile_10th_ending_balance = _require_float(
        ending_balances.quantile(0.10), "percentile_10th_ending_balance"
    )
    percentile_90th_ending_balance = _require_float(
        ending_balances.quantile(0.90), "percentile_90th_ending_balance"
    )

    # Calculate average failure month (for failed paths only)
    failure_exprs = [
        pl.when(pl.col(f"month_{t}") == 0.0)
        .then(pl.lit(t))
        .otherwise(None)
        .alias(f"fail_{t}")
        for t in range(1, m + 1)
    ]
    df_fails = df.select(failure_exprs)

    df_first_fail = df_fails.select(pl.min_horizontal(pl.all()).alias("first_fail_month"))
    failed_paths = df_first_fail.filter(pl.col("first_fail_month").is_not_null())

    if failed_paths.height > 0:
        average_failure_month = _require_float(
            failed_paths["first_fail_month"].mean(), "average_failure_month"
        )
    else:
        average_failure_month = 0.0

    # Format monthly paths for UI rendering (transposing the first 100 paths)
    num_visualized_paths = min(n, 100)
    month_cols = [f"month_{t}" for t in range(m + 1)]
    paths_subset = df.head(num_visualized_paths).select(month_cols)

    # Transpose paths_subset to shape (M+1, num_visualized_paths)
    transposed = paths_subset.transpose(column_names=[f"path_{i}" for i in range(num_visualized_paths)])
    transposed = transposed.with_columns(pl.Series("month", list(range(m + 1))))

    # Convert to dict of lists
    monthly_paths = transposed.to_dict(as_series=False)

    return SimulationResults(
        success_probability=success_probability,
        median_ending_balance=median_ending_balance,
        percentile_10th_ending_balance=percentile_10th_ending_balance,
        percentile_90th_ending_balance=percentile_90th_ending_balance,
        average_failure_month=average_failure_month,
        monthly_paths=monthly_paths,
    )
