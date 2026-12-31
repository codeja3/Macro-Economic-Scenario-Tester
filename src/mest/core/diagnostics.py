"""Diagnostics engine: Sensitivity Tornado scanner and Year-by-Year Cash-Flow Ledger.

Provides variance-reduced (shared-seed) parameter sensitivity sweeps and
auditable annual cash-flow ledgers with RFC-4180 CSV export.
"""

from collections.abc import Sequence
import csv
from dataclasses import dataclass, replace
import io
import math

import polars as pl

from mest.core.simulator import SimulationConfig, SimulationResults, run_simulation


@dataclass(frozen=True)
class SensitivityBar:
    """One ranked parameter perturbation bar for a Sensitivity Tornado chart."""

    lever: str
    low_label: str
    high_label: str
    low_success: float
    high_success: float
    delta_low_pp: float
    delta_high_pp: float
    impact_spread_pp: float


@dataclass(frozen=True)
class SensitivityScanResult:
    """Complete Sensitivity Tornado scan ranked descending by survival impact."""

    baseline_success_probability: float
    bars: tuple[SensitivityBar, ...]


@dataclass(frozen=True)
class AnnualLedgerRow:
    """One auditable year of real-dollar portfolio balances and planned cash flows."""

    year: int
    start_balance_p50: float
    end_balance_p50: float
    end_balance_p10: float
    end_balance_p90: float
    planned_base_spending: float
    scheduled_incomes: float
    scheduled_expenses: float
    net_planned_withdrawal: float
    implied_growth_p50: float


def _build_lever_specs(
    base_cfg: SimulationConfig,
) -> list[tuple[str, str, SimulationConfig, str, SimulationConfig]]:
    """Builds clamped ±1-step perturbed SimulationConfig pairs for the active mode."""
    spend_low = max(0.0, base_cfg.monthly_withdrawal - 500.0)
    spend_high = base_cfg.monthly_withdrawal + 500.0

    prin_low = max(0.0, base_cfg.starting_principal - 100_000.0)
    prin_high = base_cfg.starting_principal + 100_000.0

    fee_low = max(0.0, base_cfg.annual_fee_rate - 0.005)
    fee_high = min(0.05, base_cfg.annual_fee_rate + 0.005)

    dur_low = max(60, base_cfg.simulation_duration_months - 24)
    dur_high = min(360, base_cfg.simulation_duration_months + 24)

    specs: list[tuple[str, str, SimulationConfig, str, SimulationConfig]] = [
        (
            "Base Monthly Spending (±$500/mo)",
            f"${spend_low:,.0f}/mo",
            replace(base_cfg, monthly_withdrawal=spend_low),
            f"${spend_high:,.0f}/mo",
            replace(base_cfg, monthly_withdrawal=spend_high),
        ),
        (
            "Starting Principal (±$100k)",
            f"${prin_high:,.0f}",
            replace(base_cfg, starting_principal=prin_high),
            f"${prin_low:,.0f}",
            replace(base_cfg, starting_principal=prin_low),
        ),
        (
            "Annual Fee / ER (±0.50%)",
            f"{fee_low * 100:.2f}%",
            replace(base_cfg, annual_fee_rate=fee_low),
            f"{fee_high * 100:.2f}%",
            replace(base_cfg, annual_fee_rate=fee_high),
        ),
        (
            "Planning Horizon (±2 yrs)",
            f"{dur_low // 12} yrs",
            replace(base_cfg, simulation_duration_months=dur_low),
            f"{dur_high // 12} yrs",
            replace(base_cfg, simulation_duration_months=dur_high),
        ),
    ]

    if base_cfg.simulation_mode == "stochastic":
        ret_low = max(-0.99, base_cfg.mean_return_annual - 0.01)
        ret_high = base_cfg.mean_return_annual + 0.01
        inf_low = max(-0.99, base_cfg.inflation_annual - 0.01)
        inf_high = base_cfg.inflation_annual + 0.01
        vol_low = max(0.0, base_cfg.volatility_annual - 0.04)
        vol_high = base_cfg.volatility_annual + 0.04

        specs.extend(
            [
                (
                    "Expected Return (±1.0%)",
                    f"{ret_high * 100:.1f}%",
                    replace(base_cfg, mean_return_annual=ret_high),
                    f"{ret_low * 100:.1f}%",
                    replace(base_cfg, mean_return_annual=ret_low),
                ),
                (
                    "Annual Inflation (±1.0%)",
                    f"{inf_low * 100:.1f}%",
                    replace(base_cfg, inflation_annual=inf_low),
                    f"{inf_high * 100:.1f}%",
                    replace(base_cfg, inflation_annual=inf_high),
                ),
                (
                    "Portfolio Volatility (±4.0%)",
                    f"{vol_low * 100:.1f}%",
                    replace(base_cfg, volatility_annual=vol_low),
                    f"{vol_high * 100:.1f}%",
                    replace(base_cfg, volatility_annual=vol_high),
                ),
            ]
        )
    else:
        eq_low = max(0.0, base_cfg.equity_weight - 0.20)
        eq_high = min(1.0, base_cfg.equity_weight + 0.20)
        specs.append(
            (
                "Equity Allocation (±20%)",
                f"{eq_high * 100:.0f}% Eq",
                replace(base_cfg, equity_weight=eq_high),
                f"{eq_low * 100:.0f}% Eq",
                replace(base_cfg, equity_weight=eq_low),
            )
        )
        if base_cfg.simulation_mode == "historical_bootstrap":
            specs.append(
                (
                    "Bootstrap Block Size (1m vs 24m)",
                    "1 mo",
                    replace(base_cfg, bootstrap_block_size_months=1),
                    "24 mo",
                    replace(base_cfg, bootstrap_block_size_months=24),
                )
            )
    return specs


def run_sensitivity_scan(
    config: SimulationConfig,
    historical_df: pl.DataFrame | None = None,
    *,
    scan_paths: int = 2_000,
) -> SensitivityScanResult:
    """Runs a common-random-number ±1-step sensitivity sweep ranked by survival swing.

    Args:
        config: Active SimulationConfig.
        historical_df: Required when config uses a historical simulation mode.
        scan_paths: Path cap for stochastic/bootstrap sweeps (keeps full scan <0.4s
            with zero Monte Carlo noise bias via shared seed).

    Returns:
        SensitivityScanResult with bars sorted descending by `impact_spread_pp`.
    """
    eff_paths = (
        min(config.num_paths, max(100, scan_paths))
        if config.simulation_mode != "historical_rolling"
        else config.num_paths
    )
    base_cfg = replace(config, num_paths=eff_paths)
    base_success = run_simulation(base_cfg, historical_df=historical_df).success_probability

    bars: list[SensitivityBar] = []
    for lever, low_label, low_cfg, high_label, high_cfg in _build_lever_specs(base_cfg):
        low_succ = run_simulation(low_cfg, historical_df=historical_df).success_probability
        high_succ = run_simulation(high_cfg, historical_df=historical_df).success_probability
        d_low = (low_succ - base_success) * 100.0
        d_high = (high_succ - base_success) * 100.0
        spread = max(abs(d_high - d_low), abs(d_low), abs(d_high))
        bars.append(
            SensitivityBar(
                lever=lever,
                low_label=low_label,
                high_label=high_label,
                low_success=low_succ,
                high_success=high_succ,
                delta_low_pp=round(d_low, 2),
                delta_high_pp=round(d_high, 2),
                impact_spread_pp=round(spread, 2),
            )
        )

    bars.sort(key=lambda b: b.impact_spread_pp, reverse=True)
    return SensitivityScanResult(
        baseline_success_probability=base_success,
        bars=tuple(bars),
    )


def build_annual_ledger(
    config: SimulationConfig, results: SimulationResults
) -> list[AnnualLedgerRow]:
    """Builds a year-by-year real-dollar cash-flow and balance ledger from simulation results."""
    pct = results.monthly_percentiles
    p10 = pct.get("p10", [])
    p50 = pct.get("p50", [])
    p90 = pct.get("p90", [])
    m = config.simulation_duration_months
    if len(p50) < m + 1 or len(p10) < m + 1 or len(p90) < m + 1:
        return []

    annual_inf = max(config.inflation_annual, 0.0)
    monthly_inf = (1.0 + annual_inf) ** (1.0 / 12.0) - 1.0
    total_years = math.ceil(m / 12)
    rows: list[AnnualLedgerRow] = []

    for yr in range(1, total_years + 1):
        m_start = (yr - 1) * 12 + 1
        m_end = min(yr * 12, m)
        months_in_year = m_end - m_start + 1

        planned_base = config.monthly_withdrawal * months_in_year
        incomes = 0.0
        expenses = 0.0
        for t in range(m_start, m_end + 1):
            deflator = (1.0 + monthly_inf) ** t
            for ev in config.cash_flows:
                if ev.start_month <= t <= ev.end_month:
                    amt = ev.monthly_amount if ev.inflation_adjusted else ev.monthly_amount / deflator
                    if ev.kind == "income":
                        incomes += amt
                    else:
                        expenses += amt

        net_w = planned_base + expenses - incomes
        start_p50 = float(p50[m_start - 1])
        end_p50 = float(p50[m_end])
        end_p10 = float(p10[m_end])
        end_p90 = float(p90[m_end])
        implied_growth = end_p50 - start_p50 + net_w

        rows.append(
            AnnualLedgerRow(
                year=yr,
                start_balance_p50=round(start_p50, 2),
                end_balance_p50=round(end_p50, 2),
                end_balance_p10=round(end_p10, 2),
                end_balance_p90=round(end_p90, 2),
                planned_base_spending=round(planned_base, 2),
                scheduled_incomes=round(incomes, 2),
                scheduled_expenses=round(expenses, 2),
                net_planned_withdrawal=round(net_w, 2),
                implied_growth_p50=round(implied_growth, 2),
            )
        )
    return rows


def ledger_to_csv(rows: Sequence[AnnualLedgerRow]) -> str:
    """Serializes annual cash-flow ledger rows into an RFC-4180 CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "year",
            "start_balance_p50",
            "planned_base_spending",
            "scheduled_incomes",
            "scheduled_expenses",
            "net_planned_withdrawal",
            "implied_growth_p50",
            "end_balance_p50",
            "end_balance_p10",
            "end_balance_p90",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.year,
                f"{r.start_balance_p50:.2f}",
                f"{r.planned_base_spending:.2f}",
                f"{r.scheduled_incomes:.2f}",
                f"{r.scheduled_expenses:.2f}",
                f"{r.net_planned_withdrawal:.2f}",
                f"{r.implied_growth_p50:.2f}",
                f"{r.end_balance_p50:.2f}",
                f"{r.end_balance_p10:.2f}",
                f"{r.end_balance_p90:.2f}",
            ]
        )
    return buf.getvalue()
