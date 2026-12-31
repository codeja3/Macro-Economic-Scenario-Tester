"""Binary-search solver for maximum sustainable bridge monthly withdrawals.

This module finds the highest monthly bridge withdrawal that achieves a target
success probability while holding all other simulation parameters fixed.
"""

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np
import polars as pl

from mest.core.simulator import (
    SimulationConfig,
    _build_return_matrix,
    run_simulation,
)


@dataclass(frozen=True)
class SolverResult:
    """Result returned by the safe bridge withdrawal binary-search solver."""

    max_bridge_monthly_withdrawal: float
    achieved_success_probability: float
    target_success_probability: float
    iterations: int
    feasible: bool


def _fast_success_probability(
    returns: np.ndarray[Any, Any],
    starting_principal: float,
    bridge_duration: int,
    bridge_withdrawal: float,
    post_bridge_withdrawal: float,
) -> float:
    """Evaluates path survival fraction directly on the pre-built (M, N) return matrix."""
    m, n = returns.shape
    balances = np.full(n, starting_principal, dtype=np.float64)
    for t in range(1, m + 1):
        w_t = bridge_withdrawal if t <= bridge_duration else post_bridge_withdrawal
        balances -= w_t
        np.maximum(balances, 0.0, out=balances)
        balances *= 1.0 + returns[t - 1]
        np.maximum(balances, 0.0, out=balances)
    return float(np.mean(balances > 0.0))


def solve_safe_bridge_withdrawal(
    config: SimulationConfig,
    target_success: float = 0.90,
    historical_df: pl.DataFrame | None = None,
    tolerance: float = 50.0,
    max_iterations: int = 20,
) -> SolverResult:
    """Finds the maximum monthly bridge withdrawal meeting a target success rate.

    Args:
        config: Base simulation configuration.
        target_success: Required survival fraction in (0.0, 1.0].
        historical_df: Required when config uses a historical simulation mode.
        tolerance: Convergence bracket width in dollars (must be > 0).
        max_iterations: Maximum binary search iterations (must be >= 1).

    Returns:
        SolverResult describing the maximum safe bridge withdrawal and achieved rate.

    Raises:
        ValueError: If target_success, tolerance, max_iterations, or bridge duration
            are invalid.
    """
    if not math.isfinite(target_success) or target_success <= 0.0 or target_success > 1.0:
        raise ValueError("target_success must be finite and in (0.0, 1.0].")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and > 0.0.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if config.bridge_duration_months <= 0:
        raise ValueError("bridge_duration_months must be > 0 to solve bridge withdrawal.")

    returns, _ = _build_return_matrix(config, historical_df)

    low = 0.0
    low_prob = _fast_success_probability(
        returns,
        config.starting_principal,
        config.bridge_duration_months,
        low,
        config.post_bridge_monthly_withdrawal,
    )
    if low_prob < target_success:
        return SolverResult(
            max_bridge_monthly_withdrawal=0.0,
            achieved_success_probability=low_prob,
            target_success_probability=target_success,
            iterations=1,
            feasible=False,
        )

    # Upper bound: withdrawing more than starting_principal on month 1 guarantees 0% survival
    high = max(config.starting_principal + 1.0, config.bridge_monthly_withdrawal * 2.0, 100.0)
    while (
        _fast_success_probability(
            returns,
            config.starting_principal,
            config.bridge_duration_months,
            high,
            config.post_bridge_monthly_withdrawal,
        )
        >= target_success
        and high < config.starting_principal * 10.0 + 1_000_000.0
    ):
        high *= 2.0

    best_w = low
    best_prob = low_prob
    iterations = 0

    for step in range(1, max_iterations + 1):
        iterations = step
        if high - low <= tolerance:
            break
        mid = 0.5 * (low + high)
        prob = _fast_success_probability(
            returns,
            config.starting_principal,
            config.bridge_duration_months,
            mid,
            config.post_bridge_monthly_withdrawal,
        )
        if prob >= target_success:
            low = mid
            best_w = mid
            best_prob = prob
        else:
            high = mid

    # Final exact verification via Polars run_simulation for bit-exact UI consistency
    verified = run_simulation(
        replace(config, bridge_monthly_withdrawal=best_w),
        historical_df=historical_df,
    )
    return SolverResult(
        max_bridge_monthly_withdrawal=best_w,
        achieved_success_probability=verified.success_probability
        if verified.success_probability >= target_success
        else best_prob,
        target_success_probability=target_success,
        iterations=iterations,
        feasible=True,
    )
