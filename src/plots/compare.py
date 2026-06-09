"""Multi-run comparison figures: joint evaluation curves and joint Pareto."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from run_data import RunData, resolve_trial, run_label, score_objective

from .constraints import add_constraint_shapes
from .style import COLORS, axis, placeholder_figure, rgba


def compare_run_color(idx: int) -> str:
    return COLORS[idx % len(COLORS)]


def _eval_intervals(runs: list[RunData]) -> list[tuple[Any, Any] | None]:
    out: list[tuple[Any, Any] | None] = []
    for r in runs:
        traj = ((r.config.get("evaluation") or {}).get("trajectory") or {}).get(
            "time_interval"
        )
        if isinstance(traj, (list, tuple)) and len(traj) == 2:
            out.append((traj[0], traj[1]))
        else:
            out.append(None)
    return out


def shared_constraints(runs: list[RunData]) -> dict[str, float | None] | None:
    """Constraint values common to *all* runs, or None when they disagree."""
    keys = ("speedup_min", "error_max", "score_min")
    out: dict[str, float | None] = {}
    for key in keys:
        values = {getattr(r, key, None) for r in runs}
        if len(values) != 1:
            return None
        out[key] = next(iter(values))
    return out


def make_compare_eval_figure(
    runs: list[RunData],
    selected_trials: dict | None = None,
    selected_idx: int | None = None,
) -> go.Figure:
    """Correctness + perf of each run's selected (else best) trial, colored by run.

    Dims non-selected runs when ``selected_idx`` is set; ``selected_trials`` maps
    ``"<run_idx>"`` → trial_id picked from the Pareto plot.
    """
    # Interval consistency check moves here so the figure component stays stable.
    intervals = _eval_intervals(runs)
    interval_keys = {tuple(iv) if iv is not None else None for iv in intervals}
    if len(interval_keys) > 1:
        interval_detail = "; ".join(
            f"{run_label(r)}: {iv}" for r, iv in zip(runs, intervals)
        )
        return placeholder_figure(
            "Evaluation intervals differ — cannot plot correctness / performance."
            f"<br><span style='font-size:11px'>{interval_detail}</span>"
        )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Inference time (ms)",
            "Reference render time (ms)",
            "Correctness error",
            "",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    for idx, r in enumerate(runs):
        color = compare_run_color(idx)
        bt = resolve_trial(r, idx, selected_trials)
        if bt is None:
            continue
        is_selected = selected_idx is None or selected_idx == idx
        line_opacity = 1.0 if is_selected else 0.12
        band_alpha = 0.15 if is_selected else 0.03
        ph = bt.performance_history
        if ph:
            steps = [h["perf/step"] for h in ph]
            for row, col, mean_k, min_k, max_k in [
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
                mean_v = [h[mean_k] for h in ph]
                min_v = [h[min_k] for h in ph]
                max_v = [h[max_k] for h in ph]
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=min_v,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=r.run_id,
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
                        legendgroup=r.run_id,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=mean_v,
                        mode="lines",
                        name=run_label(r),
                        line=dict(color=color, width=2),
                        opacity=line_opacity,
                        legendgroup=r.run_id,
                        showlegend=(row == 1 and col == 1),
                        hovertemplate=f"{run_label(r)}<br>step=%{{x}}<br>%{{y:.4f}} ms<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
        ch = bt.correctness_history
        if ch:
            steps = [h["correctness/step"] for h in ch]
            # New entries use "correctness/error"; legacy used "correctness/mse".
            errors = [h.get("correctness/error", h.get("correctness/mse")) for h in ch]
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=errors,
                    mode="lines",
                    name=run_label(r),
                    line=dict(color=color, width=2),
                    opacity=line_opacity,
                    legendgroup=r.run_id,
                    showlegend=False,
                    hovertemplate=f"{run_label(r)}<br>step=%{{x}}<br>error=%{{y:.3e}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

    fig.update_yaxes(title_text="ms", row=1, col=1, **axis())
    fig.update_yaxes(title_text="ms", row=1, col=2, **axis())
    fig.update_yaxes(title_text="Error", type="log", row=2, col=1, **axis())
    fig.update_xaxes(title_text="Trajectory step", row=2, col=1, **axis())
    fig.update_xaxes(title_text="Trajectory step", row=2, col=2, **axis())
    fig.update_xaxes(row=1, col=1, **axis())
    fig.update_xaxes(row=1, col=2, **axis())
    fig.update_yaxes(row=2, col=2, **axis())
    fig.update_layout(
        height=560,
        showlegend=True,
        legend=dict(orientation="h", y=-0.08),
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=50),
    )
    return fig


def make_compare_pareto_figure(
    runs: list[RunData],
    selected_trials: dict | None = None,
    selected_idx: int | None = None,
) -> go.Figure:
    """Pareto plot across all trials of all runs; color by run; star = each run's best.

    Non-selected runs are dimmed (opacity 0.2) when ``selected_idx`` is active. Each
    marker carries ``customdata=[run_idx, trial_id]`` so clicks identify the trial;
    trials picked in ``selected_trials`` ({"<run_idx>": trial_id}) get a ring overlay.
    """
    fig = go.Figure()

    all_points: list[tuple[float, float]] = []
    y_values: list[float] = []
    # (x, y, color) for trials explicitly picked per run — drawn as a ring overlay.
    selected_points: list[tuple[float, float, str]] = []

    x_values: list[float] = []
    for idx, r in enumerate(runs):
        color = compare_run_color(idx)
        is_selected = selected_idx is None or selected_idx == idx
        circle_opacity = 0.6 if is_selected else 0.2
        star_opacity = 1.0 if is_selected else 0.2
        valid_trials = [
            t
            for t in r.trials
            if t.error_mean is not None and t.speedup_ratio is not None
        ]
        if not valid_trials:
            continue
        best_id = r.best_trial_id
        feasible = [t for t in valid_trials if t.status != "constraint_violated"]
        violated = [t for t in valid_trials if t.status == "constraint_violated"]

        # Star the full Pareto frontier for MOBO runs (pareto_trial_ids populated
        # only for multi-objective); single-objective falls back to the one best.
        pareto_ids = set(getattr(r, "pareto_trial_ids", []) or [])
        star_ids = pareto_ids if pareto_ids else ({best_id} if best_id else set())

        # Feasible, non-starred → circles.
        circle_trials = [t for t in feasible if t.trial_id not in star_ids]
        if circle_trials:
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in circle_trials],
                    y=[t.speedup_ratio for t in circle_trials],
                    mode="markers",
                    marker=dict(symbol="circle", size=9, color=color),
                    opacity=circle_opacity,
                    name=run_label(r),
                    legendgroup=r.run_id,
                    customdata=[[idx, t.trial_id] for t in circle_trials],
                    hovertext=[
                        f"{run_label(r)} · {t.trial_id}<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×"
                        for t in circle_trials
                    ],
                    hoverinfo="text",
                    showlegend=True,
                )
            )
        # Constraint-violated → x markers (dimmed).
        if violated:
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in violated],
                    y=[t.speedup_ratio for t in violated],
                    mode="markers",
                    marker=dict(symbol="x", size=9, color=color),
                    opacity=circle_opacity * 0.6,
                    name=run_label(r) + " (violated)",
                    legendgroup=r.run_id,
                    showlegend=not circle_trials,
                    customdata=[[idx, t.trial_id] for t in violated],
                    hovertext=[
                        f"{run_label(r)} · {t.trial_id}<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×<br><b>constraint violated</b>"
                        for t in violated
                    ],
                    hoverinfo="text",
                )
            )
        # Pareto-optimal (feasible) → stars. For MOBO this is the whole frontier;
        # for single-objective it's just the best trial.
        star_trials = [t for t in feasible if t.trial_id in star_ids]
        if star_trials:
            is_frontier = bool(pareto_ids)
            star_suffix = " (pareto)" if is_frontier else " (best)"
            point_note = "Pareto-optimal" if is_frontier else "best"
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in star_trials],
                    y=[t.speedup_ratio for t in star_trials],
                    mode="markers",
                    marker=dict(
                        symbol="star",
                        size=20,
                        color=color,
                        line=dict(color="gold", width=2),
                    ),
                    opacity=star_opacity,
                    name=run_label(r) + star_suffix,
                    legendgroup=r.run_id,
                    showlegend=not circle_trials,  # avoid duplicate legend
                    customdata=[[idx, t.trial_id] for t in star_trials],
                    hovertext=[
                        f"{run_label(r)} · {point_note} {t.trial_id}"
                        f"<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×"
                        for t in star_trials
                    ],
                    hoverinfo="text",
                )
            )
        # Ring overlay for the trial explicitly picked for this run (if any).
        picked_id = (selected_trials or {}).get(str(idx))
        if picked_id:
            picked = next((t for t in valid_trials if t.trial_id == picked_id), None)
            if picked is not None:
                selected_points.append((picked.error_mean, picked.speedup_ratio, color))
        for t in valid_trials:
            y_values.append(t.speedup_ratio)
            x_values.append(t.error_mean)
        # Frontier is over feasible points only.
        for t in feasible:
            all_points.append((t.error_mean, t.speedup_ratio))

    if not x_values:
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
            template="plotly_white", height=520, margin=dict(l=60, r=20, t=40, b=40)
        )
        return fig

    y_min = min(y_values)
    y_max = max(y_values)
    y_span = y_max - y_min
    y_pad = max(y_span * 0.05, y_max * 0.03, 0.05)
    y_lower = max(y_min - y_pad, 0.0)
    y_upper = y_max + y_pad

    # Faint grey 1× reference line.
    fig.add_hline(y=1.0, line_width=1.0, line_dash="dot", line_color="#cbd5e1")

    # Constraint regions: only when every compared run shares them (common in a
    # suite). Otherwise we keep the per-trial × markers but skip the shading.
    shared = shared_constraints(runs)
    if shared is not None and any(v is not None for v in shared.values()):
        score_obj = None
        if shared.get("score_min") is not None and all(
            (getattr(r, "objective_mode", None) or "").lower() != "multi" for r in runs
        ):
            score_obj = score_objective(runs[0])
        add_constraint_shapes(
            fig,
            speedup_min=shared.get("speedup_min"),
            error_max=shared.get("error_max"),
            score_min=shared.get("score_min"),
            score_objective=score_obj,
            x_min=min(x_values) * 0.8,
            x_max=max(x_values) * 1.25,
            y_lower=y_lower,
            y_upper=y_upper,
        )

    # Pareto frontier across union of feasible points (min error, max speedup).
    sorted_pts = sorted(all_points, key=lambda p: p[0])
    pareto_x: list[float] = []
    pareto_y: list[float] = []
    max_s = float("-inf")
    for mse, sp in sorted_pts:
        if sp >= max_s:
            pareto_x.append(mse)
            pareto_y.append(sp)
            max_s = sp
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

    # Ring overlay marking each run's explicitly picked trial.
    if selected_points:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in selected_points],
                y=[p[1] for p in selected_points],
                mode="markers",
                marker=dict(
                    symbol="circle-open",
                    size=22,
                    color=[p[2] for p in selected_points],
                    line=dict(width=3),
                ),
                name="Selected trial",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    fig.update_layout(
        xaxis=axis(title="Error", type="log"),
        yaxis=axis(title="Speedup ratio", range=[y_lower, y_upper]),
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=520,
        margin=dict(l=50, r=10, t=30, b=60),
    )
    return fig
