"""Constraint markers and infeasible-region shading for Pareto-style plots."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Red used for infeasible constraint regions / markers.
CONSTRAINT_RED = "#ef4444"
CONSTRAINT_FILL = "rgba(239, 68, 68, 0.10)"


def constraint_marker(status: str | None) -> str | None:
    """Marker symbol for a trial by status, or None to skip (no metrics).

    ``succeeded`` → circle, ``constraint_violated`` → x (drawn dimmed by the
    caller), ``error``/unknown → None.
    """
    if status == "constraint_violated":
        return "x"
    if status in (None, "error"):
        return None
    return "circle"


def add_constraint_shapes(
    fig: go.Figure,
    *,
    speedup_min: float | None,
    error_max: float | None,
    score_min: float | None,
    score_objective: Any = None,
    x_min: float,
    x_max: float,
    y_lower: float,
    y_upper: float,
) -> None:
    """Draw red infeasible regions for the active constraints on a Pareto plot.

    The plot is error (x, log) vs speedup (y). ``speedup_min``/``error_max`` are
    straight line + shaded half-plane; ``score_min`` (single-objective) is the
    grid-evaluated ``score < score_min`` region of ``score_objective``.
    """
    if speedup_min is not None and speedup_min > y_lower:
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="y",
            x0=0,
            x1=1,
            y0=y_lower,
            y1=min(speedup_min, y_upper),
            fillcolor=CONSTRAINT_FILL,
            line=dict(width=0),
            layer="below",
        )
        fig.add_hline(
            y=speedup_min, line_width=1.4, line_dash="dash", line_color=CONSTRAINT_RED
        )

    if error_max is not None and error_max < x_max:
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=max(error_max, x_min),
            x1=x_max,
            y0=0,
            y1=1,
            fillcolor=CONSTRAINT_FILL,
            line=dict(width=0),
            layer="below",
        )
        fig.add_vline(
            x=error_max, line_width=1.4, line_dash="dash", line_color=CONSTRAINT_RED
        )

    if score_min is not None and score_objective is not None:
        import numpy as np

        try:
            xs = np.logspace(np.log10(max(x_min, 1e-12)), np.log10(x_max), 60)
            ys = np.linspace(y_lower, y_upper, 60)
            z = np.empty((len(ys), len(xs)), dtype=float)
            for i, sp in enumerate(ys):
                for j, err in enumerate(xs):
                    z[i, j] = float(score_objective.evaluate(float(err), float(sp)))
            fig.add_trace(
                go.Contour(
                    x=xs,
                    y=ys,
                    z=z,
                    contours=dict(
                        type="constraint", operation="<", value=float(score_min)
                    ),
                    fillcolor=CONSTRAINT_FILL,
                    line=dict(color=CONSTRAINT_RED, width=1.4),
                    showscale=False,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        except Exception:
            # Never let a plotting edge case break the figure.
            pass
