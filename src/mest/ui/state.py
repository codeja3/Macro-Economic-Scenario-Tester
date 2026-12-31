"""Per-client RAM-only application state, caching, and opt-in JSON plan serialization.

This module replaces Streamlit's `@st.cache_data` and `st.session_state` with
explicit, framework-agnostic LRU caches and a per-client `AppState` dataclass
that stays strictly in memory for the lifetime of a browser session.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import polars as pl

from mest.core.cashflows import CashFlowEvent, cashflow_from_dict, cashflow_to_dict
from mest.core.crises import CRISIS_BY_ID
from mest.core.data_loader import load_historical_data
from mest.core.simulator import (
    SimulationConfig,
    SimulationMode,
    SimulationResults,
    compute_historical_regime_stats,
    run_simulation,
)
from mest.llm.classifier import classify_scenario

DATA_CSV_PATH = Path(__file__).resolve().parents[3] / "data" / "historical_regimes.csv"
PLAN_SCHEMA_VERSION = 1

MODE_LABELS: dict[SimulationMode, str] = {
    "stochastic": "Monte Carlo Stochastic",
    "historical_bootstrap": "Historical Bootstrap (Block)",
    "historical_rolling": "Historical Rolling Cohorts",
}


@lru_cache(maxsize=4)
def get_historical_data(path: Path = DATA_CSV_PATH) -> pl.DataFrame:
    """Loads and caches historical economic regimes from a package-anchored CSV path."""
    return load_historical_data(path)


@lru_cache(maxsize=64)
def get_cached_simulation(
    config: SimulationConfig, data_path: Path = DATA_CSV_PATH
) -> SimulationResults:
    """Runs and caches simulations keyed on immutable SimulationConfig."""
    hist_df = get_historical_data(data_path) if config.simulation_mode != "stochastic" else None
    return run_simulation(config, historical_df=hist_df)


def clear_caches() -> None:
    """Clears all LRU simulation and historical-data caches (primarily for testing)."""
    get_cached_simulation.cache_clear()
    get_historical_data.cache_clear()


def _clamp_int(val: Any, low: int, high: int, default: int) -> int:
    """Converts and clamps an integer field safely."""
    try:
        return max(low, min(high, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val: Any, low: float, high: float, default: float) -> float:
    """Converts and clamps a float field safely."""
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, parsed))


@dataclass
class AppState:
    """Per-client RAM-only UI state for a single MEST browser session."""

    starting_principal: int = 1_000_000
    simulation_duration_months: int = 360
    bridge_duration_months: int = 60
    bridge_monthly_withdrawal: int = 6_000
    post_bridge_monthly_withdrawal: int = 4_000
    simulation_mode: SimulationMode = "stochastic"
    mean_return_pct: float = 7.0
    volatility_pct: float = 12.0
    inflation_pct: float = 3.0
    equity_weight_pct: int = 60
    bootstrap_block_size_months: int = 12
    num_paths: int = 10_000
    seed: int = 42
    cash_flows: list[CashFlowEvent] = field(default_factory=list)
    guardrail_enabled: bool = False
    guardrail_drawdown_threshold_pct: int = 20
    guardrail_withdrawal_cut_pct: int = 10
    selected_crises: list[str] = field(default_factory=list)
    selected_model: str = "llama3"
    available_models: list[str] = field(default_factory=list)
    chart_view: str = "Percentile Fan Chart"
    target_success_pct: int = 90
    pin_label: str = "Plan 1"
    solver_result: dict[str, Any] | None = None
    saved_scenarios: list[dict[str, Any]] = field(default_factory=list)
    baseline_analysis: dict[str, str] | None = None
    messages: list[dict[str, str]] = field(default_factory=list)

    def build_config(self, hist_df: pl.DataFrame) -> SimulationConfig:
        """Builds a validated SimulationConfig from current UI slider values."""
        clamped_bridge = min(
            max(0, int(self.bridge_duration_months)), int(self.simulation_duration_months)
        )
        self.bridge_duration_months = clamped_bridge

        if self.simulation_mode == "stochastic":
            mean_ret = float(self.mean_return_pct) / 100.0
            vol = float(self.volatility_pct) / 100.0
            inf = float(self.inflation_pct) / 100.0
            eq_weight = 0.60
        else:
            eq_weight = float(self.equity_weight_pct) / 100.0
            mean_ret, vol, inf = compute_historical_regime_stats(hist_df, equity_weight=eq_weight)

        return SimulationConfig(
            starting_principal=float(self.starting_principal),
            bridge_duration_months=clamped_bridge,
            bridge_monthly_withdrawal=float(self.bridge_monthly_withdrawal),
            post_bridge_monthly_withdrawal=float(self.post_bridge_monthly_withdrawal),
            simulation_duration_months=int(self.simulation_duration_months),
            simulation_mode=self.simulation_mode,
            mean_return_annual=mean_ret,
            volatility_annual=vol,
            inflation_annual=inf,
            seed=int(self.seed),
            num_paths=int(self.num_paths),
            equity_weight=eq_weight,
            bootstrap_block_size_months=int(self.bootstrap_block_size_months),
            cash_flows=tuple(self.cash_flows),
            guardrail_enabled=bool(self.guardrail_enabled),
            guardrail_drawdown_threshold=float(self.guardrail_drawdown_threshold_pct) / 100.0,
            guardrail_withdrawal_cut=float(self.guardrail_withdrawal_cut_pct) / 100.0,
        )

    def build_stats_payload(
        self, config: SimulationConfig, results: SimulationResults
    ) -> dict[str, Any]:
        """Constructs the statistical JSON payload passed to the local Ollama analyst."""
        regime = classify_scenario(
            config.mean_return_annual, config.volatility_annual, config.inflation_annual
        )
        return {
            "starting_principal": config.starting_principal,
            "bridge_duration_months": config.bridge_duration_months,
            "bridge_monthly_withdrawal": config.bridge_monthly_withdrawal,
            "post_bridge_monthly_withdrawal": config.post_bridge_monthly_withdrawal,
            "simulation_duration_months": config.simulation_duration_months,
            "simulation_mode": config.simulation_mode,
            "mean_return_annual": round(config.mean_return_annual, 6),
            "volatility_annual": round(config.volatility_annual, 6),
            "inflation_annual": round(config.inflation_annual, 6),
            "equity_weight": config.equity_weight,
            "bootstrap_block_size_months": config.bootstrap_block_size_months,
            "cash_flows": [cashflow_to_dict(cf) for cf in config.cash_flows],
            "guardrail_enabled": config.guardrail_enabled,
            "guardrail_drawdown_threshold": config.guardrail_drawdown_threshold,
            "guardrail_withdrawal_cut": config.guardrail_withdrawal_cut,
            "average_spending_cut_pct": round(results.average_spending_cut_pct, 2),
            "pct_paths_guardrail_triggered": round(results.pct_paths_guardrail_triggered, 4),
            "num_evaluated_paths": results.num_evaluated_paths,
            "worst_cohort_start_date": results.worst_cohort_start_date,
            "best_cohort_start_date": results.best_cohort_start_date,
            "success_probability": results.success_probability,
            "median_ending_balance": results.median_ending_balance,
            "percentile_10th_ending_balance": results.percentile_10th_ending_balance,
            "percentile_90th_ending_balance": results.percentile_90th_ending_balance,
            "average_failure_month": results.average_failure_month,
            "regime_classification": regime,
        }

    def to_plan_dict(self) -> dict[str, Any]:
        """Serializes active plan parameters, cash flows, guardrails, and crises to a dict."""
        return {
            "schema_version": PLAN_SCHEMA_VERSION,
            "starting_principal": int(self.starting_principal),
            "simulation_duration_months": int(self.simulation_duration_months),
            "bridge_duration_months": int(self.bridge_duration_months),
            "bridge_monthly_withdrawal": int(self.bridge_monthly_withdrawal),
            "post_bridge_monthly_withdrawal": int(self.post_bridge_monthly_withdrawal),
            "simulation_mode": self.simulation_mode,
            "mean_return_pct": float(self.mean_return_pct),
            "volatility_pct": float(self.volatility_pct),
            "inflation_pct": float(self.inflation_pct),
            "equity_weight_pct": int(self.equity_weight_pct),
            "bootstrap_block_size_months": int(self.bootstrap_block_size_months),
            "num_paths": int(self.num_paths),
            "seed": int(self.seed),
            "guardrail_enabled": bool(self.guardrail_enabled),
            "guardrail_drawdown_threshold_pct": int(self.guardrail_drawdown_threshold_pct),
            "guardrail_withdrawal_cut_pct": int(self.guardrail_withdrawal_cut_pct),
            "selected_crises": list(self.selected_crises),
            "cash_flows": [cashflow_to_dict(cf) for cf in self.cash_flows],
        }

    def export_plan_json(self) -> str:
        """Returns pretty-printed schema-versioned JSON for opt-in local download."""
        return json.dumps(self.to_plan_dict(), indent=2)

    def from_plan_dict(self, data: dict[str, Any]) -> None:
        """Loads and validates plan settings from a parsed JSON dictionary into RAM state."""
        if not isinstance(data, dict):
            raise TypeError("Invalid plan file: root JSON value must be an object.")
        version = data.get("schema_version")
        if version != PLAN_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported plan schema_version: {version!r} (expected {PLAN_SCHEMA_VERSION})."
            )

        raw_mode = str(data.get("simulation_mode", "stochastic"))
        if raw_mode == "historical_bootstrap":
            mode: SimulationMode = "historical_bootstrap"
        elif raw_mode == "historical_rolling":
            mode = "historical_rolling"
        else:
            mode = "stochastic"

        raw_cfs = data.get("cash_flows", [])
        if not isinstance(raw_cfs, list):
            raise TypeError("Invalid plan file: 'cash_flows' must be a list.")
        parsed_cfs = [cashflow_from_dict(item) for item in raw_cfs if isinstance(item, dict)]

        raw_crises = data.get("selected_crises", [])
        parsed_crises = (
            [str(c) for c in raw_crises if str(c) in CRISIS_BY_ID]
            if isinstance(raw_crises, list)
            else []
        )

        dur = _clamp_int(data.get("simulation_duration_months"), 60, 360, 360)
        self.starting_principal = _clamp_int(data.get("starting_principal"), 0, 50_000_000, 1_000_000)
        self.simulation_duration_months = dur
        self.bridge_duration_months = _clamp_int(
            data.get("bridge_duration_months"), 0, min(120, dur), 60
        )
        self.bridge_monthly_withdrawal = _clamp_int(
            data.get("bridge_monthly_withdrawal"), 0, 100_000, 6_000
        )
        self.post_bridge_monthly_withdrawal = _clamp_int(
            data.get("post_bridge_monthly_withdrawal"), 0, 100_000, 4_000
        )
        self.simulation_mode = mode
        self.mean_return_pct = _clamp_float(data.get("mean_return_pct"), -5.0, 15.0, 7.0)
        self.volatility_pct = _clamp_float(data.get("volatility_pct"), 0.0, 30.0, 12.0)
        self.inflation_pct = _clamp_float(data.get("inflation_pct"), 0.0, 15.0, 3.0)
        self.equity_weight_pct = _clamp_int(data.get("equity_weight_pct"), 0, 100, 60)
        self.bootstrap_block_size_months = _clamp_int(
            data.get("bootstrap_block_size_months"), 1, 60, 12
        )
        self.num_paths = _clamp_int(data.get("num_paths"), 1_000, 20_000, 10_000)
        self.seed = _clamp_int(data.get("seed"), 1, 1_000_000, 42)
        self.guardrail_enabled = bool(data.get("guardrail_enabled", False))
        self.guardrail_drawdown_threshold_pct = _clamp_int(
            data.get("guardrail_drawdown_threshold_pct"), 5, 80, 20
        )
        self.guardrail_withdrawal_cut_pct = _clamp_int(
            data.get("guardrail_withdrawal_cut_pct"), 0, 50, 10
        )
        self.selected_crises = parsed_crises
        self.cash_flows = parsed_cfs
        self.solver_result = None

    def import_plan_json(self, raw_json: str) -> None:
        """Parses raw JSON text and loads validated plan parameters into RAM state."""
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as err:
            raise ValueError(f"Invalid JSON plan file: {err}") from err
        self.from_plan_dict(data)

    def pin_scenario(
        self, label: str, config: SimulationConfig, results: SimulationResults
    ) -> None:
        """Pins the current scenario in RAM (keeping at most the latest 3 scenarios)."""
        clean_label = label.strip() or f"Plan {len(self.saved_scenarios) + 1}"
        self.saved_scenarios.append(
            {
                "label": clean_label,
                "mode": MODE_LABELS[config.simulation_mode],
                "bridge": f"${config.bridge_monthly_withdrawal:,.0f}/mo ({config.bridge_duration_months}m)",
                "post_bridge": f"${config.post_bridge_monthly_withdrawal:,.0f}/mo",
                "success_prob": results.success_probability,
                "median": results.median_ending_balance,
                "p10": results.percentile_10th_ending_balance,
            }
        )
        self.saved_scenarios = self.saved_scenarios[-3:]
        self.pin_label = f"Plan {len(self.saved_scenarios) + 1}"

    def clear_pinned(self) -> None:
        """Clears all RAM-pinned comparison scenarios."""
        self.saved_scenarios = []
        self.pin_label = "Plan 1"

    def build_comparison_rows(
        self, config: SimulationConfig, results: SimulationResults
    ) -> list[dict[str, str]]:
        """Formats Active + Pinned scenarios with deltas for tabular rendering."""
        rows: list[dict[str, str]] = [
            {
                "Scenario": "Active (Current)",
                "Mode": MODE_LABELS[config.simulation_mode],
                "Bridge": f"${config.bridge_monthly_withdrawal:,.0f}/mo ({config.bridge_duration_months}m)",
                "Success": f"{results.success_probability * 100:.1f}%",
                "Delta Success": "-",
                "Median End": f"${results.median_ending_balance:,.0f}",
                "Delta Median": "-",
            }
        ]
        for sc in self.saved_scenarios:
            d_succ = (float(sc["success_prob"]) - results.success_probability) * 100.0
            d_med = float(sc["median"]) - results.median_ending_balance
            rows.append(
                {
                    "Scenario": str(sc["label"]),
                    "Mode": str(sc["mode"]),
                    "Bridge": str(sc["bridge"]),
                    "Success": f"{float(sc['success_prob']) * 100:.1f}%",
                    "Delta Success": f"{d_succ:+.1f} pp",
                    "Median End": f"${float(sc['median']):,.0f}",
                    "Delta Median": f"${d_med:+,.0f}",
                }
            )
        return rows

    def build_chat_history_for_llm(self) -> list[dict[str, str]]:
        """Returns prior conversation turns prefixed by any saved baseline analysis."""
        history: list[dict[str, str]] = []
        if self.baseline_analysis and self.baseline_analysis.get("content"):
            history.append({"role": "assistant", "content": self.baseline_analysis["content"]})
        history.extend(
            {"role": m["role"], "content": m["content"]}
            for m in self.messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        )
        return history
