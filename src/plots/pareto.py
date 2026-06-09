"""Single-run Pareto plot: error vs speedup with frontier + constraints."""

from __future__ import annotations

import plotly.graph_objects as go

from run_data import RunData, score_objective

from .constraints import add_constraint_shapes, constraint_marker
from .style import COLORS, axis, metric_label_for_run, trial_label


def make_pareto_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Scatter plot of error vs speedup ratio with Pareto frontier highlighted."""
    valid = [
        (trial, trial.error_mean, trial.speedup_ratio)
        for trial in run.trials
        if trial.error_mean is not None and trial.speedup_ratio is not None
    ]

    fig = go.Figure()

    if not valid:
        fig.add_annotation(
            text="No error / speedup data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )
        fig.update_layout(
            template="plotly_white",
            height=600,
            margin=dict(l=60, r=20, t=40, b=40),
        )
        return fig

    y_values = [speedup for _, _, speedup in valid]
    y_min = min(y_values)
    y_max = max(y_values)
    y_span = y_max - y_min
    y_pad = max(y_span * 0.05, y_max * 0.03, 0.05)
    y_lower = max(y_min - y_pad, 0.0)
    y_upper = y_max + y_pad

    x_values = [err for _, err, _ in valid]
    x_lo = min(x_values) * 0.8
    x_hi = max(x_values) * 1.25

    # Faint grey baseline at 1× (no speedup) — a reference, not a constraint.
    fig.add_hline(y=1.0, line_width=1.0, line_dash="dot", line_color="#cbd5e1")

    # Red infeasible regions for whatever constraints this run set.
    add_constraint_shapes(
        fig,
        speedup_min=getattr(run, "speedup_min", None),
        error_max=getattr(run, "error_max", None),
        score_min=getattr(run, "score_min", None),
        score_objective=score_objective(run),
        x_min=x_lo,
        x_max=x_hi,
        y_lower=y_lower,
        y_upper=y_upper,
    )

    metric_label = metric_label_for_run(run)
    pareto_ids = set(getattr(run, "pareto_trial_ids", []) or [])

    for idx, trial in enumerate(run.trials):
        if trial.error_mean is None or trial.speedup_ratio is None:
            continue
        symbol = constraint_marker(trial.status)
        if symbol is None:
            continue
        violated = trial.status == "constraint_violated"
        color = COLORS[idx % len(COLORS)]
        is_best = trial.trial_id == run.best_trial_id
        # Star the full Pareto frontier for MOBO runs (pareto_ids populated only
        # for multi-objective); single-objective falls back to the one best trial.
        is_starred = is_best or (trial.trial_id in pareto_ids)
        is_selected = selected_id is not None and trial.trial_id == selected_id
        base_opacity = (
            1.0 if (selected_id is None or is_selected or is_starred) else 0.2
        )
        opacity = base_opacity * (0.55 if violated else 1.0)
        marker_symbol = "star" if (is_starred and not violated) else symbol
        marker_color = "#9ca3af" if violated else color
        label = trial_label(trial, run.varied_hparam_keys)
        status_note = "<br><b>constraint violated</b>" if violated else ""
        fig.add_trace(
            go.Scatter(
                x=[trial.error_mean],
                y=[trial.speedup_ratio],
                mode="markers",
                marker=dict(
                    symbol=marker_symbol,
                    size=18
                    if (is_starred and not violated)
                    else (12 if is_selected else 9),
                    color=marker_color,
                    line=dict(
                        color="gold" if (is_starred and not violated) else marker_color,
                        width=2 if (is_starred and not violated) else 0,
                    ),
                ),
                opacity=opacity,
                name=label,
                # Row index into run.trials == trial-table row, so a click selects
                # the same trial as clicking that table row.
                customdata=[[idx]],
                hovertemplate=(
                    f"{label}<br>{metric_label}={trial.error_mean:.3e}"
                    f"<br>speedup={trial.speedup_ratio:.3f}×{status_note}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # Pareto frontier line (minimise error, maximise speedup). Prefer the
    # backend-computed feasible frontier; else a greedy scan over feasible trials.
    if pareto_ids:
        front = [
            (t.error_mean, t.speedup_ratio)
            for t in run.trials
            if t.trial_id in pareto_ids
            and t.error_mean is not None
            and t.speedup_ratio is not None
        ]
        front.sort(key=lambda p: p[0])
        pareto_x = [e for e, _ in front]
        pareto_y = [s for _, s in front]
    else:
        feasible = sorted(
            ((err, sp) for tr, err, sp in valid if tr.status == "succeeded"),
            key=lambda x: x[0],
        )
        pareto_x, pareto_y = [], []
        max_speedup = float("-inf")
        for err, speedup in feasible:
            if speedup >= max_speedup:
                pareto_x.append(err)
                pareto_y.append(speedup)
                max_speedup = speedup

    if len(pareto_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=pareto_x,
                y=pareto_y,
                mode="lines",
                line=dict(color="black", width=1.5, dash="dot"),
                name="Pareto front",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    fig.update_layout(
        xaxis=axis(title=metric_label, type="log"),
        yaxis=axis(title="Speedup ratio", range=[y_lower, y_upper]),
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=10, t=30, b=50),
        uirevision=run.run_id,
    )
    return fig
