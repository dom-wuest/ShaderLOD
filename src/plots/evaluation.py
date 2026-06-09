"""Evaluation figure: per-trajectory inference/reference time and correctness."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from run_data import RunData

from .style import COLORS, axis, metric_label_for_run, rgba, trial_label


def make_eval_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """2×2 grid: inference time (top-left), reference time (top-right), error (bottom-left)."""
    metric_label = metric_label_for_run(run)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Inference time (ms)",
            "Reference render time (ms)",
            f"Correctness error ({metric_label})",
            "",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    for idx, trial in enumerate(run.trials):
        color = COLORS[idx % len(COLORS)]
        is_selected = selected_id is None or trial.trial_id == selected_id
        line_opacity = 1.0 if is_selected else 0.12
        band_alpha = 0.15 if is_selected else 0.03
        label = trial_label(trial, run.varied_hparam_keys)
        group = trial.trial_id

        ph = trial.performance_history
        if ph:
            steps = [h["perf/step"] for h in ph]
            for row, col, mean_key, min_key, max_key in [
                (
                    1,
                    1,
                    "perf/inference/mean_ms",
                    "perf/inference/min_ms",
                    "perf/inference/max_ms",
                ),
                (
                    1,
                    2,
                    "perf/reference/mean_ms",
                    "perf/reference/min_ms",
                    "perf/reference/max_ms",
                ),
            ]:
                mean_v = [h[mean_key] for h in ph]
                min_v = [h[min_key] for h in ph]
                max_v = [h[max_key] for h in ph]

                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=min_v,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=group,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=max_v,
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=rgba(color, band_alpha),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=group,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=mean_v,
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=2),
                        opacity=line_opacity,
                        legendgroup=group,
                        showlegend=False,
                        hovertemplate=f"{label}<br>step=%{{x}}<br>%{{y:.4f}} ms<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

        ch = trial.correctness_history
        if ch:
            steps = [h["correctness/step"] for h in ch]
            # New entries use "correctness/error"; old runs used "correctness/mse".
            errors = [h.get("correctness/error", h.get("correctness/mse")) for h in ch]
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=errors,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=2),
                    opacity=line_opacity,
                    legendgroup=group,
                    showlegend=False,
                    hovertemplate=f"{label}<br>step=%{{x}}<br>error=%{{y:.3e}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

    fig.update_yaxes(title_text="ms", row=1, col=1, **axis())
    fig.update_yaxes(title_text="ms", row=1, col=2, **axis())
    fig.update_yaxes(title_text=metric_label, type="log", row=2, col=1, **axis())
    fig.update_xaxes(title_text="Trajectory step", row=2, col=1, **axis())
    fig.update_xaxes(title_text="Trajectory step", row=2, col=2, **axis())
    fig.update_xaxes(row=1, col=1, **axis())
    fig.update_xaxes(row=1, col=2, **axis())
    fig.update_yaxes(row=2, col=2, **axis())
    fig.update_layout(
        height=560,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=30),
        uirevision=run.run_id,
    )
    return fig
