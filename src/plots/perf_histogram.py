"""Reference vs optimized render-time histogram for one trial."""

from __future__ import annotations

import plotly.graph_objects as go

from run_data import RunData

from .style import C_ACCENT_GREEN, C_HIST_OPT, C_HIST_REF, C_TEXT_FAINT


def make_perf_histogram(run: RunData, trial_id: str | None) -> go.Figure:
    """Histogram of reference vs inference render times for one trial."""
    # Resolve trial — prefer explicit selection, fall back to best trial.
    target_id = trial_id or run.best_trial_id
    trial = next((t for t in run.trials if t.trial_id == target_id), None)
    if trial is None and run.trials:
        trial = run.trials[0]

    fig = go.Figure()

    if trial is None or not trial.performance_history:
        fig.add_annotation(
            text="No performance data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=200,
            margin=dict(l=40, r=10, t=30, b=30),
        )
        return fig

    ph = trial.performance_history
    ref_vals = [
        h["perf/reference/mean_ms"] for h in ph if "perf/reference/mean_ms" in h
    ]
    inf_vals = [
        h["perf/inference/mean_ms"] for h in ph if "perf/inference/mean_ms" in h
    ]

    if not ref_vals or not inf_vals:
        fig.add_annotation(
            text="No timing data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=200,
            margin=dict(l=40, r=10, t=30, b=30),
        )
        return fig

    import numpy as np

    ref_arr = np.array(ref_vals)
    inf_arr = np.array(inf_vals)
    speedup = (
        float(np.mean(ref_arr) / np.mean(inf_arr)) if np.mean(inf_arr) > 0 else 0.0
    )

    all_vals = list(ref_vals) + list(inf_vals)
    lo, hi = min(all_vals), max(all_vals)
    span = hi - lo or 1.0
    nbins = 20

    fig.add_trace(
        go.Histogram(
            x=ref_vals,
            name="Reference",
            xbins=dict(
                start=lo - span * 0.05, end=hi + span * 0.05, size=span * 1.1 / nbins
            ),
            marker=dict(
                color=C_HIST_REF, opacity=0.45, line=dict(color=C_HIST_REF, width=1.5)
            ),
            histnorm="percent",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=inf_vals,
            name="Optimized",
            xbins=dict(
                start=lo - span * 0.05, end=hi + span * 0.05, size=span * 1.1 / nbins
            ),
            marker=dict(
                color=C_HIST_OPT, opacity=0.45, line=dict(color=C_HIST_OPT, width=1.5)
            ),
            histnorm="percent",
        )
    )

    # Vertical mean lines
    for val, color in [
        (float(np.mean(ref_arr)), C_HIST_REF),
        (float(np.mean(inf_arr)), C_HIST_OPT),
    ]:
        fig.add_vline(x=val, line_width=1.5, line_dash="dash", line_color=color)

    label = trial.wandb_run_name or trial.trial_id
    _axis = dict(
        showline=True,
        linewidth=1,
        linecolor="#d1d5db",
        mirror=True,
        showgrid=True,
        gridcolor="#f0f0f0",
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Render time (ms)",
        yaxis_title="Frequency (%)",
        xaxis=_axis,
        yaxis=_axis,
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        template="plotly_white",
        height=220,
        margin=dict(l=45, r=10, t=40, b=35),
        title=dict(
            text=f"{speedup:.2f}× speedup  ·  {label}",
            font=dict(size=11, color=C_ACCENT_GREEN),
            x=0,
            xanchor="left",
        ),
        uirevision=run.run_id,
    )
    return fig
