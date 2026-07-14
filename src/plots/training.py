"""Training/validation loss curves (one trace per trial)."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from run_data import RunData, ensure_training_history

from .style import COLORS, axis, trial_label


def make_training_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Side-by-side: training loss (left) and validation loss (right)."""
    # Parse the W&B loss protobufs on demand (deferred out of ``load_run``).
    ensure_training_history(run)
    loss_metric = next(
        (
            t.training_history.loss_metric
            for t in run.trials
            if t.training_history and t.training_history.has_data
        ),
        "L2Relative",
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=[
            f"Training loss  ({loss_metric})",
            f"Validation loss  ({loss_metric})",
        ],
        horizontal_spacing=0.06,
    )

    any_data = False
    for idx, trial in enumerate(run.trials):
        th = trial.training_history
        if th is None or not th.has_data:
            continue
        any_data = True
        color = COLORS[idx % len(COLORS)]
        is_selected = selected_id is None or trial.trial_id == selected_id
        label = trial_label(trial, run.varied_hparam_keys)
        common = dict(
            mode="lines",
            line=dict(color=color, width=2),
            opacity=1.0 if is_selected else 0.12,
            legendgroup=trial.trial_id,
            showlegend=False,
            hovertemplate=f"{label}<br>epoch=%{{x}}<br>loss=%{{y:.4e}}<extra></extra>",
        )
        fig.add_trace(
            go.Scatter(x=th.epochs, y=th.train_loss, name=label, **common), row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=th.epochs, y=th.val_loss, name=label, **common), row=1, col=2
        )

    if not any_data:
        fig.add_annotation(
            text="No training history available<br>(W&amp;B local files not found)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )

    fig.update_yaxes(title_text="Loss", type="log", row=1, col=1, **axis())
    fig.update_yaxes(row=1, col=2, **axis())
    fig.update_xaxes(title_text="Epoch", row=1, col=1, **axis())
    fig.update_xaxes(title_text="Epoch", row=1, col=2, **axis())
    fig.update_layout(
        height=380,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=30),
        uirevision=run.run_id,
    )
    return fig
