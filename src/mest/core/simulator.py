"""Vectorized Monte Carlo and decumulation simulation engine using Polars.

This module implements the mathematical decumulation stress-testing engine
supporting stochastic (lognormal), circular historical block bootstrap, and
historical rolling cohort simulation modes with real-return inflation deflation,
multi-stream COLA/nominal cash flows, and dynamic spending guardrails.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
import polars as pl

from mest.core.cashflows import CashFlowEvent, build_cashflow_vectors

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
    monthly_withdrawal: float                  # Baseline real monthly spending ($) before cash flows
    simulation_duration_months: int            # Range: 60 - 360
    simulation_mode: SimulationMode
    mean_return_annual: float                  # Arithmetic nominal annual mean (stochastic mode)
    volatility_annual: float                   # Annual volatility (stochastic mode)
    inflation_annual: float                    # Annual inflation rate (stochastic mode)
    seed: int = 42
    num_paths: int = 10000
    equity_weight: float = 0.60
    bootstrap_block_size_months: int = 12
    cash_flows: tuple[CashFlowEvent, ...] = ()
    guardrail_enabled: bool = False
    guardrail_drawdown_threshold: float = 0.20
    guardrail_withdrawal_cut: float = 0.10
    annual_fee_rate: float = 0.0

    def _validate_finiteness(self) -> None:
        """Ensures all floating-point parameters are finite numbers."""
        float_fields = {
            "starting_principal": self.starting_principal,
            "monthly_withdrawal": self.monthly_withdrawal,
            "mean_return_annual": self.mean_return_annual,
            "volatility_annual": self.volatility_annual,
            "inflation_annual": self.inflation_annual,
            "equity_weight": self.equity_weight,
            "guardrail_drawdown_threshold": self.guardrail_drawdown_threshold,
            "guardrail_withdrawal_cut": self.guardrail_withdrawal_cut,
            "annual_fee_rate": self.annual_fee_rate,
        }
        for name, val in float_fields.items():
            if not math.isfinite(val):
                raise ValueError(f"Parameter '{name}' must be finite, got {val}.")

    def _validate_macro_bounds(self) -> None:
        """Validates economic rate, weight, block-size, and guardrail constraints."""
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
        if not 0.05 <= self.guardrail_drawdown_threshold <= 0.80:
            raise ValueError("Parameter 'guardrail_drawdown_threshold' must be between 0.05 and 0.80.")
        if not 0.0 <= self.guardrail_withdrawal_cut <= 0.50:
            raise ValueError("Parameter 'guardrail_withdrawal_cut' must be between 0.0 and 0.50.")
        if not 0.0 <= self.annual_fee_rate <= 0.05:
            raise ValueError("Parameter 'annual_fee_rate' must be between 0.0 and 0.05.")

    def __post_init__(self) -> None:
        """Validates configuration invariants immediately on construction."""
        self._validate_finiteness()
        if self.simulation_duration_months < 60 or self.simulation_duration_months > 360:
            raise ValueError("Simulation duration must be between 60 and 360 months.")
        if self.simulation_mode not in ("stochastic", "historical_bootstrap", "historical_rolling"):
            raise ValueError(f"Unknown simulation mode: {self.simulation_mode}")
        if self.starting_principal < 0.0:
            raise ValueError("Starting principal must be non-negative.")
        if self.monthly_withdrawal < 0.0:
            raise ValueError("Monthly withdrawal must be non-negative.")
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
    average_spending_cut_pct: float = 0.0
    pct_paths_guardrail_triggered: float = 0.0


def _validate_historical_df(
    historical_df: pl.DataFrame, require_date: bool = False
) -> None:
    """Validates historical DataFrame schema, completeness, and numeric bounds."""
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


_BOND_REMAINING_YEARS = 10.0 - (1.0 / 12.0)
_BOND_REMAINING_SEMIANNUAL = 2.0 * _BOND_REMAINING_YEARS


def compute_treasury_10yr_total_returns(
    yields_annual: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Computes monthly constant-maturity 10-Yr Treasury total returns.

    Models holding a par 10-year semiannual coupon Treasury purchased at y_{t-1}
    and revalued one month later (remaining maturity 10 - 1/12 years) at y_t,
    capturing both monthly coupon income (y_{t-1}/12) and exact semiannual
    duration/convexity price changes. Row 0 uses y_{-1} = y_0.
    """
    y_curr = np.asarray(yields_annual, dtype=np.float64)
    if y_curr.size == 0:
        return np.empty(0, dtype=np.float64)
    y_prev = np.empty_like(y_curr)
    y_prev[0] = y_curr[0]
    if y_curr.size > 1:
        y_prev[1:] = y_curr[:-1]

    coupon_income = y_prev / 12.0
    near_zero = np.abs(y_curr) < 1e-10
    safe_y = np.where(near_zero, 1.0, y_curr)
    disc = (1.0 + safe_y / 2.0) ** (-_BOND_REMAINING_SEMIANNUAL)
    p_end_nonzero = (y_prev / safe_y) * (1.0 - disc) + disc
    p_end_zero = 1.0 + y_prev * _BOND_REMAINING_YEARS
    p_end = np.where(near_zero, p_end_zero, p_end_nonzero)
    return np.asarray(coupon_income + (p_end - 1.0), dtype=np.float64)


def _compute_historical_real_returns_and_cpi(
    historical_df: pl.DataFrame, equity_weight: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Computes paired monthly real portfolio returns (with bond total return) and CPI rates."""
    treasury_annual = historical_df["treasury_10yr_yield"].to_numpy()
    treasury_monthly = compute_treasury_10yr_total_returns(treasury_annual)
    sp500_monthly = historical_df["sp500_tr_return"].to_numpy()
    cpi_monthly = np.asarray(historical_df["cpi_index"].to_numpy(), dtype=np.float64)

    combined_nominal = (
        equity_weight * sp500_monthly + (1.0 - equity_weight) * treasury_monthly
    )
    real_returns = np.asarray(
        (1.0 + combined_nominal) / (1.0 + cpi_monthly) - 1.0, dtype=np.float64
    )
    return real_returns, cpi_monthly


def compute_historical_regime_stats(
    historical_df: pl.DataFrame, equity_weight: float = 0.60
) -> tuple[float, float, float]:
    """Computes empirical annualized return, volatility, and inflation from historical data."""
    if not math.isfinite(equity_weight) or equity_weight < 0.0 or equity_weight > 1.0:
        raise ValueError("Equity weight must be between 0.0 and 1.0.")
    _validate_historical_df(historical_df)

    treasury_annual = historical_df["treasury_10yr_yield"].to_numpy()
    treasury_monthly = compute_treasury_10yr_total_returns(treasury_annual)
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


def _apply_monthly_fee_drag(
    returns: np.ndarray[Any, Any], annual_fee_rate: float
) -> np.ndarray[Any, Any]:
    """Applies exact monthly compounded annual expense-ratio fee drag in-place."""
    if annual_fee_rate > 0.0:
        monthly_fee_factor = (1.0 - annual_fee_rate) ** (1.0 / 12.0)
        returns += 1.0
        returns *= monthly_fee_factor
        returns -= 1.0
    return returns


def _build_return_and_inflation_matrices(
    config: SimulationConfig,
    historical_df: pl.DataFrame | None,
    *,
    need_cum_inflation: bool,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None, list[str] | None]:
    """Generates contiguous (M, N) real monthly returns, optional cumulative inflation, and dates."""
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
        cum_inf = None
        if need_cum_inflation:
            factors = (1.0 + inflation_monthly) ** np.arange(1, m + 1, dtype=np.float64)
            cum_inf = np.broadcast_to(factors[:, None], (m, n)).copy()
        return _apply_monthly_fee_drag(returns, config.annual_fee_rate), cum_inf, None

    if historical_df is None:
        raise ValueError(
            f"Historical data DataFrame must be provided for {config.simulation_mode} mode."
        )

    if config.simulation_mode == "historical_bootstrap":
        _validate_historical_df(historical_df)
        real_hist, cpi_hist = _compute_historical_real_returns_and_cpi(
            historical_df, config.equity_weight
        )
        hist_len = len(real_hist)
        block_size = config.bootstrap_block_size_months
        if block_size == 1:
            indices = rng.integers(0, hist_len, size=(m, n))
        else:
            num_blocks = math.ceil(m / block_size)
            starts = rng.integers(0, hist_len, size=(num_blocks, n))
            block_indices = (
                starts[:, None, :] + np.arange(block_size)[None, :, None]
            ) % hist_len
            indices = block_indices.reshape(num_blocks * block_size, n)[:m]

        cum_inf = (
            np.ascontiguousarray(np.cumprod(1.0 + cpi_hist[indices], axis=0))
            if need_cum_inflation
            else None
        )
        return (
            _apply_monthly_fee_drag(
                np.ascontiguousarray(real_hist[indices]), config.annual_fee_rate
            ),
            cum_inf,
            None,
        )

    # historical_rolling: evaluate every contiguous M-month historical cohort
    _validate_historical_df(historical_df, require_date=True)
    if historical_df.height < m:
        raise ValueError(
            f"Historical data must contain at least {m} months for historical_rolling mode, "
            f"got {historical_df.height}."
        )
    real_hist, cpi_hist = _compute_historical_real_returns_and_cpi(
        historical_df, config.equity_weight
    )
    num_cohorts = historical_df.height - m + 1
    row_indices = np.arange(m)[:, None] + np.arange(num_cohorts)[None, :]
    cohort_dates = [str(d) for d in historical_df["date"].head(num_cohorts).to_list()]
    cum_inf = (
        np.ascontiguousarray(np.cumprod(1.0 + cpi_hist[row_indices], axis=0))
        if need_cum_inflation
        else None
    )
    return (
        _apply_monthly_fee_drag(
            np.ascontiguousarray(real_hist[row_indices]), config.annual_fee_rate
        ),
        cum_inf,
        cohort_dates,
    )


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


def _simulate_balance_matrix(
    config: SimulationConfig,
    returns: np.ndarray[Any, Any],
    cum_inflation: np.ndarray[Any, Any] | None,
) -> tuple[pl.DataFrame, float, float]:
    """Runs the vectorized monthly recurrence in-place over `returns` with cash flows and guardrails."""
    m, n = int(returns.shape[0]), int(returns.shape[1])
    real_cf, nom_cf = build_cashflow_vectors(config.cash_flows, m)
    has_nominal = cum_inflation is not None and bool(np.any(nom_cf != 0.0))

    month_0 = np.full(n, config.starting_principal, dtype=np.float64)
    prev = month_0

    guardrail_active = (
        config.guardrail_enabled
        and config.guardrail_withdrawal_cut > 0.0
        and config.starting_principal > 0.0
    )
    floor = config.starting_principal * (1.0 - config.guardrail_drawdown_threshold)
    cut_fraction = config.guardrail_withdrawal_cut
    total_planned_base = 0.0
    total_cut_dollars = np.zeros(n, dtype=np.float64)
    ever_triggered = np.zeros(n, dtype=bool)

    base_w = config.monthly_withdrawal
    total_planned_base = base_w * m

    for t in range(1, m + 1):
        if guardrail_active and base_w > 0.0:
            triggered = (prev > 0.0) & (prev < floor)
            ever_triggered |= triggered
            saved = np.where(triggered, base_w * cut_fraction, 0.0)
            total_cut_dollars += saved
            eff_w: Any = (base_w - saved) + float(real_cf[t - 1])
        else:
            eff_w = base_w + float(real_cf[t - 1])

        if has_nominal and nom_cf[t - 1] != 0.0 and cum_inflation is not None:
            eff_w = eff_w + float(nom_cf[t - 1]) / cum_inflation[t - 1]

        # Reuse returns[t - 1] in-place to store month_t balance (avoids a second (M, N) allocation)
        ret_slice = returns[t - 1]
        ret_slice += 1.0
        ret_slice *= prev - eff_w
        np.maximum(ret_slice, 0.0, out=ret_slice)
        prev = ret_slice

    data_dict: dict[str, Any] = {
        "path_id": np.arange(n, dtype=np.int64),
        "month_0": month_0,
    }
    for t in range(1, m + 1):
        data_dict[f"month_{t}"] = returns[t - 1]
    df = pl.DataFrame(data_dict)

    avg_cut_pct = (
        float(np.mean(total_cut_dollars) / total_planned_base * 100.0)
        if guardrail_active and total_planned_base > 0.0
        else 0.0
    )
    pct_triggered = float(np.mean(ever_triggered)) if guardrail_active else 0.0
    return df, avg_cut_pct, pct_triggered


def run_simulation(
    config: SimulationConfig, historical_df: pl.DataFrame | None = None
) -> SimulationResults:
    """Executes the decumulation simulation based on the provided configuration."""
    m = config.simulation_duration_months
    need_cum_inf = any(not ev.inflation_adjusted for ev in config.cash_flows)
    returns, cum_inf, cohort_dates = _build_return_and_inflation_matrices(
        config, historical_df, need_cum_inflation=need_cum_inf
    )
    n = int(returns.shape[1])

    df, avg_cut_pct, pct_triggered = _simulate_balance_matrix(config, returns, cum_inf)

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
        average_spending_cut_pct=avg_cut_pct,
        pct_paths_guardrail_triggered=pct_triggered,
    )
