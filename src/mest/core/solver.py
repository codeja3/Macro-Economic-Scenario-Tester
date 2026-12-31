"""Binary-search solver for maximum sustainable bridge monthly withdrawals.

This module finds the highest monthly bridge withdrawal that achieves a target
success probability while holding all other simulation parameters (including
structured cash flows and dynamic spending guardrails) fixed.
"""

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np
import polars as pl

from mest.core.cashflows import build_cashflow_vectors
from mest.core.simulator import (
    SimulationConfig,
    _build_return_and_inflation_matrices,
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


def _fast_success_probability(  # noqa: PLR0913
    returns: np.ndarray[Any, Any],
    config: SimulationConfig,
    bridge_withdrawal: float,
    *,
    cum_inflation: np.ndarray[Any, Any] | None,
    real_cf: np.ndarray[Any, Any],
    nom_cf: np.ndarray[Any, Any],
) -> float:
    """Evaluates path survival fraction directly on the pre-built (M, N) return matrix."""
    m, n = returns.shape
    balances = np.full(n, config.starting_principal, dtype=np.float64)
    has_nominal = cum_inflation is not None and bool(np.any(nom_cf != 0.0))
    guardrail_active = (
        config.guardrail_enabled
        and config.guardrail_withdrawal_cut > 0.0
        and config.starting_principal > 0.0
    )
    floor = config.starting_principal * (1.0 - config.guardrail_drawdown_threshold)
    cut_fraction = config.guardrail_withdrawal_cut

    for t in range(1, m + 1):
        base_w = (
            bridge_withdrawal
            if t <= config.bridge_duration_months
            else config.post_bridge_monthly_withdrawal
        )
        if guardrail_active and base_w > 0.0:
            triggered = (balances > 0.0) & (balances < floor)
            eff_w: Any = np.where(triggered, base_w * (1.0 - cut_fraction), base_w) + float(
                real_cf[t - 1]
            )
        else:
            eff_w = base_w + float(real_cf[t - 1])

        if has_nominal and nom_cf[t - 1] != 0.0 and cum_inflation is not None:
            eff_w = eff_w + float(nom_cf[t - 1]) / cum_inflation[t - 1]

        balances = (balances - eff_w) * (1.0 + returns[t - 1])
        np.maximum(balances, 0.0, out=balances)
    return float(np.mean(balances > 0.0))


def solve_safe_bridge_withdrawal(
    config: SimulationConfig,
    target_success: float = 0.90,
    historical_df: pl.DataFrame | None = None,
    tolerance: float = 50.0,
    max_iterations: int = 20,
) -> SolverResult:
    """Finds the maximum monthly bridge withdrawal meeting a target success rate."""
    if not math.isfinite(target_success) or target_success <= 0.0 or target_success > 1.0:
        raise ValueError("target_success must be finite and in (0.0, 1.0].")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and > 0.0.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if config.bridge_duration_months <= 0:
        raise ValueError("bridge_duration_months must be > 0 to solve bridge withdrawal.")

    need_cum_inf = any(not ev.inflation_adjusted for ev in config.cash_flows)
    returns, cum_inf, _ = _build_return_and_inflation_matrices(
        config, historical_df, need_cum_inflation=need_cum_inf
    )
    real_cf, nom_cf = build_cashflow_vectors(config.cash_flows, config.simulation_duration_months)

    low = 0.0
    low_prob = _fast_success_probability(
        returns, config, low, cum_inflation=cum_inf, real_cf=real_cf, nom_cf=nom_cf
    )
    if low_prob < target_success:
        return SolverResult(
            max_bridge_monthly_withdrawal=0.0,
            achieved_success_probability=low_prob,
            target_success_probability=target_success,
            iterations=1,
            feasible=False,
        )

    high = max(config.starting_principal + 1.0, config.bridge_monthly_withdrawal * 2.0, 100.0)
    while (
        _fast_success_probability(
            returns, config, high, cum_inflation=cum_inf, real_cf=real_cf, nom_cf=nom_cf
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
            returns, config, mid, cum_inflation=cum_inf, real_cf=real_cf, nom_cf=nom_cf
        )
        if prob >= target_success:
            low = mid
            best_w = mid
            best_prob = prob
        else:
            high = mid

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
