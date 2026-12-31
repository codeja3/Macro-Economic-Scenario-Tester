"""Pure-Python Plotly figure builders for MEST decumulation visualizations.

Constructs airy, light-themed interactive Plotly `Figure` objects directly from
`SimulationResults` without Pandas or external assets.
"""

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from mest.core.crises import CrisisOverlayResult
from mest.core.diagnostics import SensitivityScanResult
from mest.core.simulator import SimulationResults

_COMMON_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "#ffffff",
    "font": {
        "color": "#334155",
        "size": 12,
        "family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    },
    "margin": {"l": 68, "r": 24, "t": 28, "b": 48},
    "height": 420,
    "xaxis": {
        "title": {"text": "Retirement Month", "font": {"color": "#64748b", "size": 12}},
        "showgrid": False,
        "linecolor": "#e2e8f0",
        "tickfont": {"color": "#64748b"},
        "zeroline": False,
    },
    "yaxis": {
        "title": {"text": "Real Portfolio Balance ($)", "font": {"color": "#64748b", "size": 12}},
        "tickprefix": "$",
        "tickformat": ",.0f",
        "gridcolor": "#f1f5f9",
        "tickfont": {"color": "#64748b"},
        "zeroline": True,
        "zerolinecolor": "rgba(220, 38, 38, 0.25)",
        "zerolinewidth": 1.5,
    },
    "hoverlabel": {
        "bgcolor": "#ffffff",
        "bordercolor": "#cbd5e1",
        "font": {"color": "#0f172a", "size": 12},
    },
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.03,
        "xanchor": "right",
        "x": 1.0,
        "bgcolor": "rgba(0,0,0,0)",
        "font": {"color": "#475569", "size": 12},
    },
}


def build_percentile_fan_figure(
    results: SimulationResults,
    crisis_overlays: Sequence[CrisisOverlayResult] | None = None,
) -> go.Figure:
    """Builds a layered Plotly P10-P90 / P25-P75 / P50 fan chart with optional crisis overlays.

    Args:
        results: Completed SimulationResults containing `monthly_percentiles`.
        crisis_overlays: Optional sequence of named historical crisis trajectories.

    Returns:
        Interactive Plotly Figure.
    """
    pct = results.monthly_percentiles
    months = pct.get("month", [])
    p10 = pct.get("p10", [])
    p25 = pct.get("p25", [])
    p50 = pct.get("p50", [])
    p75 = pct.get("p75", [])
    p90 = pct.get("p90", [])

    fig = go.Figure()

    # Outer P10-P90 shaded band
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p90,
            mode="lines",
            line={"width": 0},
            name="Best 10% (P90)",
            hovertemplate="Best 10% (P90): $%{y:,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p10,
            mode="lines",
            line={"width": 1.8, "color": "#dc2626", "dash": "dot"},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.09)",
            name="P10-P90 Envelope & Worst 10%",
            hovertemplate="Worst 10% (P10): $%{y:,.0f}<extra></extra>",
        )
    )

    # Inner P25-P75 shaded band
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p75,
            mode="lines",
            line={"width": 0},
            name="75th Percentile (P75)",
            hovertemplate="75th Pct (P75): $%{y:,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p25,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.19)",
            name="Middle 50% (P25-P75)",
            hovertemplate="25th Pct (P25): $%{y:,.0f}<extra></extra>",
        )
    )

    # Median (P50) line
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p50,
            mode="lines",
            line={"width": 3.0, "color": "#1d4ed8"},
            name="Median (P50)",
            hovertemplate="Median (P50): $%{y:,.0f}<extra></extra>",
        )
    )

    if crisis_overlays:
        for overlay in crisis_overlays:
            suffix = f" ({overlay.evaluated_months}m)" if overlay.is_partial else ""
            trace_name = f"{overlay.label}{suffix}"
            fig.add_trace(
                go.Scatter(
                    x=overlay.months,
                    y=overlay.balances,
                    mode="lines",
                    line={"width": 2.2, "color": overlay.color, "dash": "solid"},
                    name=trace_name,
                    hovertemplate=f"{trace_name}: $%{{y:,.0f}}<extra></extra>",
                )
            )

    fig.update_layout(**_COMMON_LAYOUT, hovermode="x unified")
    return fig


def build_sample_paths_figure(results: SimulationResults) -> go.Figure:
    """Builds a fast batched Plotly figure for up to 100 sample portfolio paths.

    Surviving paths are grouped into a single blue trace and depleted paths into
    a single red trace using `None` separators for smooth browser rendering.

    Args:
        results: Completed SimulationResults containing `monthly_paths`.

    Returns:
        Interactive Plotly Figure.
    """
    months = results.monthly_paths.get("month", [])
    path_cols = [col for col in results.monthly_paths if col != "month"]

    succ_x: list[float | None] = []
    succ_y: list[float | None] = []
    fail_x: list[float | None] = []
    fail_y: list[float | None] = []

    for col in path_cols:
        series = results.monthly_paths[col]
        if not series:
            continue
        if series[-1] == 0.0:
            fail_x.extend(months)
            fail_x.append(None)
            fail_y.extend(series)
            fail_y.append(None)
        else:
            succ_x.extend(months)
            succ_x.append(None)
            succ_y.extend(series)
            succ_y.append(None)

    fig = go.Figure()
    if succ_x:
        fig.add_trace(
            go.Scatter(
                x=succ_x,
                y=succ_y,
                mode="lines",
                line={"width": 1.25, "color": "rgba(37, 99, 235, 0.32)"},
                name="Surviving Paths",
                hovertemplate="Month %{x}: $%{y:,.0f}<extra>Surviving</extra>",
            )
        )
    if fail_x:
        fig.add_trace(
            go.Scatter(
                x=fail_x,
                y=fail_y,
                mode="lines",
                line={"width": 1.35, "color": "rgba(220, 38, 38, 0.45)"},
                name="Depleted Paths",
                hovertemplate="Month %{x}: $%{y:,.0f}<extra>Depleted</extra>",
            )
        )

    fig.update_layout(**_COMMON_LAYOUT, hovermode="closest")
    return fig


def build_sensitivity_tornado_figure(scan: SensitivityScanResult) -> go.Figure:
    """Builds an airy light-theme horizontal diverging Tornado bar chart.

    Ranks levers with the largest survival-probability swing at the top.

    Args:
        scan: Completed SensitivityScanResult from `run_sensitivity_scan`.

    Returns:
        Interactive Plotly Figure.
    """
    # Reverse so the highest-impact lever appears at the top of the horizontal bar chart
    ordered = list(reversed(scan.bars))
    levers = [b.lever for b in ordered]
    fav_vals = [b.delta_low_pp for b in ordered]
    adv_vals = [b.delta_high_pp for b in ordered]
    fav_hover = [
        f"{b.lever}<br>Scenario ({b.low_label}): {b.delta_low_pp:+.1f} pp "
        f"→ {b.low_success * 100:.1f}% survival<extra></extra>"
        for b in ordered
    ]
    adv_hover = [
        f"{b.lever}<br>Scenario ({b.high_label}): {b.delta_high_pp:+.1f} pp "
        f"→ {b.high_success * 100:.1f}% survival<extra></extra>"
        for b in ordered
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=levers,
            x=fav_vals,
            orientation="h",
            name="Favorable Shift",
            marker={"color": "#10b981", "line": {"width": 0}},
            hovertemplate=fav_hover,
        )
    )
    fig.add_trace(
        go.Bar(
            y=levers,
            x=adv_vals,
            orientation="h",
            name="Adverse Shift",
            marker={"color": "#ef4444", "line": {"width": 0}},
            hovertemplate=adv_hover,
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        barmode="overlay",
        font={
            "color": "#334155",
            "size": 12,
            "family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
        },
        margin={"l": 210, "r": 28, "t": 34, "b": 46},
        height=max(300, 52 * len(ordered) + 80),
        xaxis={
            "title": {
                "text": "Change in Success Probability (percentage points)",
                "font": {"color": "#64748b", "size": 12},
            },
            "gridcolor": "#f1f5f9",
            "zeroline": True,
            "zerolinecolor": "#94a3b8",
            "zerolinewidth": 1.5,
            "ticksuffix": " pp",
            "tickfont": {"color": "#64748b"},
        },
        yaxis={
            "showgrid": False,
            "tickfont": {"color": "#1e293b", "size": 12},
        },
        hoverlabel={
            "bgcolor": "#ffffff",
            "bordercolor": "#cbd5e1",
            "font": {"color": "#0f172a", "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#475569", "size": 12},
        },
    )
    return fig
