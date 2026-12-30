"""Deterministic scenario classification for economic regimes.

This module provides rules to categorize macroeconomic configurations (return,
volatility, inflation) into recognized economic regimes.
"""


import math


def classify_scenario(mean_return: float, volatility: float, inflation: float) -> str:
    """Classifies user parameters into a standard economic regime name.

    Args:
        mean_return: The annual mean return of the portfolio (as a decimal fraction).
        volatility: The annual volatility of the portfolio (as a decimal fraction).
        inflation: The annual inflation rate (as a decimal fraction).

    Returns:
        A string representing the name of the classified scenario.

    Raises:
        ValueError: If any parameter is non-finite (NaN/Inf) or volatility < 0.
    """
    for name, val in (
        ("mean_return", mean_return),
        ("volatility", volatility),
        ("inflation", inflation),
    ):
        if not math.isfinite(val):
            raise ValueError(f"Parameter '{name}' must be finite, got {val}.")
    if volatility < 0.0:
        raise ValueError(f"Volatility must be non-negative, got {volatility}.")

    # 1. Stagflation (low return, high inflation)
    if mean_return < 0.04 and inflation > 0.04:
        return "Stagflation"

    # 2. Disinflationary Growth (high return, low inflation)
    if mean_return > 0.10 and inflation < 0.02:
        return "Disinflationary Growth"

    # 3. High Volatility Stress (excessive volatility)
    if volatility > 0.20:
        return "High Volatility Stress Scenario"

    # 4. Severe Market Downturn (negative returns)
    if mean_return < 0.0:
        return "Severe Market Downturn"

    # 5. Default mixed case
    return "Mixed Custom Scenario"
