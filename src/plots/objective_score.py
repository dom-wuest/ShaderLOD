"""Objective-score-per-trial scatter with best-so-far frontier (single-objective)."""

from __future__ import annotations

import plotly.graph_objects as go

from run_data import RunData, extract_objective_dict

from .constraints import CONSTRAINT_RED
from .style import COLORS, axis, metric_label_for_run, trial_label


def make_objective_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Scatter of objective score per trial with best-so-far frontier line."""
    fig = go.Figure()

    objective_dict = extract_objective_dict(run.config) or {
        "name": "neg_error",
        "k": 50.0,
    }
    objective_name = str(objective_dict.get("name") or "neg_error")

    # Legacy: "mse_mean" was a minimisation objective. All current objectives in
    # the registry are maximisation. We keep the alias readable but always treat
    # registered objectives as maximisation.
    is_minimize = objective_name in ("mse_mean",)

    scored_pairs = [
        (idx, trial)
        for idx, trial in enumerate(run.trials)
        if trial.objective_score is not None
    ]

    if not scored_pairs:
        fig.add_annotation(
            text="No objective score data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )
        fig.update_layout(
            template="plotly_white", height=380, margin=dict(l=50, r=10, t=40, b=30)
        )
        return fig

    # Build best-so-far line (running min or max over valid scored trials in
    # index order). Constraint-violated trials are excluded from the frontier.
    bsf_x: list[int] = []
    bsf_y: list[float] = []
    running_best: float | None = None
    for idx, trial in scored_pairs:
        if trial.status == "constraint_violated":
            continue
        s = trial.objective_score
        if (
            running_best is None
            or (is_minimize and s < running_best)
            or (not is_minimize and s > running_best)
        ):
            running_best = s
        bsf_x.append(idx)
        bsf_y.append(running_best)

    if len(bsf_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=bsf_x,
                y=bsf_y,
                mode="lines",
                line=dict(color="black", width=1.5, dash="dash"),
                name="Best so far",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    # score_min constraint is a simple horizontal line on the score axis.
    score_min = getattr(run, "score_min", None)
    if score_min is not None:
        fig.add_hline(
            y=float(score_min),
            line_width=1.4,
            line_dash="dash",
            line_color=CONSTRAINT_RED,
            annotation_text=f"score ≥ {score_min:g}",
            annotation_position="top left",
            annotation_font=dict(size=10, color=CONSTRAINT_RED),
        )

    # Scatter points — one per trial.
    for idx, trial in scored_pairs:
        violated = trial.status == "constraint_violated"
        color = COLORS[idx % len(COLORS)]
        is_best = trial.trial_id == run.best_trial_id
        is_selected = selected_id is not None and trial.trial_id == selected_id
        base_opacity = 1.0 if (selected_id is None or is_selected or is_best) else 0.2
        opacity = base_opacity * (0.55 if violated else 1.0)
        symbol = "x" if violated else ("star" if is_best else "circle")
        marker_color = "#9ca3af" if violated else color
        label = trial_label(trial, run.varied_hparam_keys)
        err_str = f"{trial.error_mean:.3e}" if trial.error_mean is not None else "—"
        metric_short = metric_label_for_run(run).lower()
        status_note = "<br><b>constraint violated</b>" if violated else ""
        fig.add_trace(
            go.Scatter(
                x=[idx],
                y=[trial.objective_score],
                mode="markers",
                marker=dict(
                    symbol=symbol,
                    size=16
                    if (is_best and not violated)
                    else (11 if is_selected else 8),
                    color=marker_color,
                    line=dict(
                        color="gold" if (is_best and not violated) else marker_color,
                        width=2 if (is_best and not violated) else 0,
                    ),
                ),
                opacity=opacity,
                name=label,
                hovertemplate=(
                    f"{label}<br>trial index={idx}"
                    f"<br>objective={trial.objective_score:.4g}"
                    f"<br>{metric_short}={err_str}{status_note}"
                    f"<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        xaxis=axis(title="Trial index", tickmode="linear", dtick=1),
        yaxis=axis(title=objective_name.replace("_", " ")),
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=380,
        margin=dict(l=60, r=10, t=30, b=50),
        uirevision=run.run_id,
    )
    return fig
