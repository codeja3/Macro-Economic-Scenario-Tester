"""Per-client RAM-only application state and pure-Python caching for NiceGUI UI.

This module replaces Streamlit's `@st.cache_data` and `st.session_state` with
explicit, framework-agnostic LRU/TTL caches and a per-client `AppState`
dataclass that stays strictly in memory for the lifetime of a browser session.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl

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
        clamped_bridge = min(max(0, int(self.bridge_duration_months)), int(self.simulation_duration_months))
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
