"""Named historical crisis catalog and deterministic cohort replay overlays.

Replays the user's exact decumulation plan (withdrawals, COLA/nominal cash flows,
guardrails, and equity/bond allocation) starting at iconic U.S. historical
market crises to overlay directly onto the Percentile Fan Chart.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from mest.core.cashflows import build_cashflow_vectors
from mest.core.simulator import (
    SimulationConfig,
    _compute_historical_real_returns_and_cpi,
    _validate_historical_df,
)


@dataclass(frozen=True)
class CrisisPreset:
    """Metadata describing one curated historical macroeconomic crisis cohort."""

    crisis_id: str
    label: str
    start_date: str
    description: str
    color: str


@dataclass(frozen=True)
class CrisisOverlayResult:
    """Deterministic real-dollar balance path for one named historical crisis."""

    crisis_id: str
    label: str
    start_date: str
    color: str
    months: list[float]
    balances: list[float]
    evaluated_months: int
    is_partial: bool
    survived: bool
    ending_balance: float
    failure_month: int | None


HISTORICAL_CRISES: tuple[CrisisPreset, ...] = (
    CrisisPreset(
        crisis_id="1929_depression",
        label="1929 Depression",
        start_date="1929-09-01",
        description="Great Depression equity crash and deflationary decade.",
        color="#d97706",  # warm amber
    ),
    CrisisPreset(
        crisis_id="1966_stagflation",
        label="1966 Stagflation",
        start_date="1966-01-01",
        description="Worst historical 30-year retirement cohort: flat stocks and persistent inflation.",
        color="#7c3aed",  # refined violet
    ),
    CrisisPreset(
        crisis_id="1973_oil_shock",
        label="1973 Oil Shock",
        start_date="1973-01-01",
        description="1973-74 bear market paired with double-digit CPI spikes.",
        color="#0d9488",  # crisp teal
    ),
    CrisisPreset(
        crisis_id="2000_dotcom",
        label="2000 Dot-Com",
        start_date="2000-03-01",
        description="Lost decade: back-to-back 2000-02 tech bust and 2008 financial crisis.",
        color="#ea580c",  # burnt orange
    ),
    CrisisPreset(
        crisis_id="2008_gfc",
        label="2008 Financial Crisis",
        start_date="2007-10-01",
        description="Global Financial Crisis early-retirement SORR shock.",
        color="#db2777",  # rose-magenta
    ),
)

CRISIS_BY_ID: dict[str, CrisisPreset] = {c.crisis_id: c for c in HISTORICAL_CRISES}


def _replay_single_cohort(
    config: SimulationConfig,
    real_returns: np.ndarray[tuple[int], np.dtype[np.float64]],
    cpi_slice: np.ndarray[tuple[int], np.dtype[np.float64]],
    preset: CrisisPreset,
) -> CrisisOverlayResult:
    """Replays one contiguous historical slice against the user's exact plan."""
    eval_m = len(real_returns)
    real_cf, nom_cf = build_cashflow_vectors(config.cash_flows, eval_m)
    has_nominal = bool(np.any(nom_cf != 0.0))
    cum_inf = np.cumprod(1.0 + cpi_slice) if has_nominal else None

    guardrail_active = (
        config.guardrail_enabled
        and config.guardrail_withdrawal_cut > 0.0
        and config.starting_principal > 0.0
    )
    floor = config.starting_principal * (1.0 - config.guardrail_drawdown_threshold)
    cut_fraction = config.guardrail_withdrawal_cut

    balances: list[float] = [float(config.starting_principal)]
    bal = float(config.starting_principal)
    failure_month: int | None = None

    for t in range(1, eval_m + 1):
        base_w = (
            config.bridge_monthly_withdrawal
            if t <= config.bridge_duration_months
            else config.post_bridge_monthly_withdrawal
        )
        if guardrail_active and base_w > 0.0 and 0.0 < bal < floor:
            base_w *= 1.0 - cut_fraction

        eff_w = base_w + float(real_cf[t - 1])
        if has_nominal and nom_cf[t - 1] != 0.0 and cum_inf is not None:
            eff_w += float(nom_cf[t - 1]) / float(cum_inf[t - 1])

        bal = max(0.0, (bal - eff_w) * (1.0 + float(real_returns[t - 1])))
        balances.append(bal)
        if bal == 0.0 and failure_month is None:
            failure_month = t

    return CrisisOverlayResult(
        crisis_id=preset.crisis_id,
        label=preset.label,
        start_date=preset.start_date,
        color=preset.color,
        months=[float(t) for t in range(eval_m + 1)],
        balances=balances,
        evaluated_months=eval_m,
        is_partial=eval_m < config.simulation_duration_months,
        survived=bal > 0.0,
        ending_balance=bal,
        failure_month=failure_month,
    )


def run_crisis_overlays(
    config: SimulationConfig,
    historical_df: pl.DataFrame,
    crisis_ids: tuple[str, ...],
) -> list[CrisisOverlayResult]:
    """Replays the selected named historical crises against the active simulation config.

    Args:
        config: Active SimulationConfig (withdrawals, cash flows, guardrails, equity weight).
        historical_df: Validated historical regimes DataFrame containing a `date` column.
        crisis_ids: Ordered tuple of crisis identifiers from `HISTORICAL_CRISES`.

    Returns:
        List of `CrisisOverlayResult` matching `crisis_ids` order.

    Raises:
        ValueError: If any crisis_id is unknown or its start date is missing from `historical_df`.
    """
    if not crisis_ids:
        return []

    _validate_historical_df(historical_df, require_date=True)
    for cid in crisis_ids:
        if cid not in CRISIS_BY_ID:
            raise ValueError(f"Unknown crisis identifier: {cid!r}")

    dates = [str(d) for d in historical_df["date"].to_list()]
    date_to_idx = {d: idx for idx, d in enumerate(dates)}
    real_hist, cpi_hist = _compute_historical_real_returns_and_cpi(
        historical_df, config.equity_weight
    )

    results: list[CrisisOverlayResult] = []
    for cid in crisis_ids:
        preset = CRISIS_BY_ID[cid]
        start_idx = date_to_idx.get(preset.start_date)
        if start_idx is None:
            raise ValueError(
                f"Start date {preset.start_date} for crisis '{cid}' not found in historical data."
            )
        end_idx = min(start_idx + config.simulation_duration_months, len(real_hist))
        results.append(
            _replay_single_cohort(
                config,
                real_hist[start_idx:end_idx],
                cpi_hist[start_idx:end_idx],
                preset,
            )
        )
    return results
