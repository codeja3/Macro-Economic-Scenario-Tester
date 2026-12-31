"""Pure-Python Plotly figure builders for MEST decumulation visualizations.

Constructs dark-themed interactive Plotly `Figure` objects directly from
`SimulationResults` without Pandas or external assets.
"""

from typing import Any

import plotly.graph_objects as go

from mest.core.simulator import SimulationResults

_COMMON_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(15, 23, 42, 0.45)",
    "font": {
        "color": "#e2e8f0",
        "family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    },
    "margin": {"l": 65, "r": 25, "t": 20, "b": 48},
    "height": 420,
    "xaxis": {
        "title": "Month",
        "gridcolor": "rgba(148, 163, 184, 0.14)",
        "zeroline": False,
    },
    "yaxis": {
        "title": "Real Portfolio Balance ($)",
        "tickprefix": "$",
        "tickformat": ",.0f",
        "gridcolor": "rgba(148, 163, 184, 0.14)",
        "zeroline": True,
        "zerolinecolor": "rgba(239, 68, 68, 0.35)",
    },
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "right",
        "x": 1.0,
        "bgcolor": "rgba(0,0,0,0)",
    },
}


def build_percentile_fan_figure(results: SimulationResults) -> go.Figure:
    """Builds a layered Plotly P10-P90 / P25-P75 / P50 shaded percentile fan chart.

    Args:
        results: Completed SimulationResults containing `monthly_percentiles`.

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
            hovertemplate="P90: $%{y:,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p10,
            mode="lines",
            line={"width": 1.8, "color": "#ef4444", "dash": "dash"},
            fill="tonexty",
            fillcolor="rgba(99, 102, 241, 0.16)",
            name="Worst 10% (P10) / P10-P90 Band",
            hovertemplate="P10: $%{y:,.0f}<extra></extra>",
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
            hovertemplate="P75: $%{y:,.0f}<extra></extra>",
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
            fillcolor="rgba(99, 102, 241, 0.34)",
            name="Interquartile Band (P25-P75)",
            hovertemplate="P25: $%{y:,.0f}<extra></extra>",
        )
    )

    # Median (P50) line
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p50,
            mode="lines",
            line={"width": 2.8, "color": "#38bdf8"},
            name="Median (P50)",
            hovertemplate="Median (P50): $%{y:,.0f}<extra></extra>",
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
                line={"width": 1.3, "color": "rgba(59, 130, 246, 0.45)"},
                name="Surviving Paths",
                hovertemplate="Month %{x}: $%{y:,.0f}<extra>Success</extra>",
            )
        )
    if fail_x:
        fig.add_trace(
            go.Scatter(
                x=fail_x,
                y=fail_y,
                mode="lines",
                line={"width": 1.4, "color": "rgba(239, 68, 68, 0.55)"},
                name="Failed Paths",
                hovertemplate="Month %{x}: $%{y:,.0f}<extra>Failed</extra>",
            )
        )

    fig.update_layout(**_COMMON_LAYOUT, hovermode="closest")
    return fig
