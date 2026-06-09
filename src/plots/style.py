"""Shared styling, palette and formatting for the pure figure builders.

No ``dash`` import — only plotly/numpy. Dashboard chrome colors live separately
in ``dashboard.theme``; the few hex values shared with plots are duplicated here
on purpose to keep ``plots`` independent of ``dashboard``.
"""

from __future__ import annotations

from typing import Any

import plotly.colors
import plotly.graph_objects as go

# Qualitative palette — trials/runs are colored by index against this.
COLORS: list[str] = plotly.colors.qualitative.D3

# Plot-semantic colors.
C_TEXT_FAINT = "#888"
C_TEXT_MUTED = "#555"
C_BG_WHITE = "#ffffff"
C_ACCENT_GREEN = "#16a34a"
C_HIST_REF = "#a78bfa"
C_HIST_OPT = "#60a5fa"

# Standard axis decoration shared by most builders.
_AX = dict(
    showline=True,
    linewidth=1,
    linecolor="#d1d5db",
    mirror=True,
    showgrid=True,
    gridcolor="#f0f0f0",
)


def axis(**overrides: Any) -> dict[str, Any]:
    """Return a copy of the shared axis dict with optional overrides applied."""
    return {**_AX, **overrides}


def _parse_hex(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _parse_hex(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def fmt_val(val: Any) -> str:
    if isinstance(val, float):
        if val != 0 and (abs(val) < 1e-3 or abs(val) >= 1e4):
            return f"{val:.3e}"
        return f"{val:.4g}"
    return str(val)


def fmt_sci(val: float | None) -> str:
    return "—" if val is None else f"{val:.3e}"


def fmt_ratio(val: float | None) -> str:
    return "—" if val is None else f"{val:.3f}"


def fmt_objective_score(val: float | None) -> str:
    return "—" if val is None else f"{val:.4g}"


def trial_label(trial: Any, varied_keys: list[str]) -> str:
    if not varied_keys:
        return trial.trial_id
    return ", ".join(f"{k}={fmt_val(trial.hparams.get(k))}" for k in varied_keys)


def metric_label_for_run(run: Any) -> str:
    """Display label for the configured error metric (e.g. 'MSE', 'FLIP', 'error')."""
    for trial in run.trials:
        name = getattr(trial, "metric_name", None)
        if name:
            return name.split("_")[0].upper()
    metric = (run.config.get("evaluation") or {}).get("metric")
    if isinstance(metric, str) and metric:
        return metric.split("_")[0].upper()
    return "error"


def placeholder_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=C_TEXT_FAINT),
    )
    figure.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return figure
