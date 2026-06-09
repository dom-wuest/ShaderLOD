"""Run-duration breakdown bars + fine-grained training CPU breakdown."""

from __future__ import annotations

import json

import plotly.graph_objects as go

from run_data import RunData
from run_data.wandb_io import find_wandb_run_dir

from .style import C_TEXT_FAINT, C_TEXT_MUTED


def cpu_profile_level(run: RunData) -> str:
    """CPU profiling level recorded in the run config ('off' | 'coarse' | 'fine')."""
    profiling = run.config.get("profiling") or {}
    return str(profiling.get("cpu_level", "off")).strip().lower()


def _duration_axis_unit(total_seconds: float) -> tuple[str, float]:
    if total_seconds >= 3600:
        return "hours", 3600.0
    if total_seconds >= 60:
        return "minutes", 60.0
    return "seconds", 1.0


def _top_duration_segments(
    segments: list[tuple[str, float, str]], *, limit: int = 4
) -> list[tuple[str, float, str]]:
    ranked = sorted(
        (
            (index, label, value, color)
            for index, (label, value, color) in enumerate(segments)
        ),
        key=lambda item: (-item[2], item[0]),
    )
    selected = [(label, value, color) for _, label, value, color in ranked[:limit]]
    other = sum(value for _, _, value, _ in ranked[limit:])
    if other > 0:
        selected.append(("Other", other, "#9ca3af"))
    return selected


def _load_trial_wandb_summaries(run: RunData) -> dict[str, dict]:
    """Read wandb-summary.json per trial. Returns {trial_id: summary_dict}."""
    wandb_dir = run.run_dir / "wandb"
    result: dict[str, dict] = {}
    if not wandb_dir.exists():
        return result
    for trial in run.trials:
        match = find_wandb_run_dir(wandb_dir, trial.trial_id)
        if match is None:
            continue
        summary_path = match / "files" / "wandb-summary.json"
        if summary_path.exists():
            try:
                with open(summary_path) as f:
                    result[trial.trial_id] = json.load(f)
            except Exception:
                pass
    return result


def _compute_segment(
    run: RunData, wandb_summaries: dict[str, dict], fit_duration: float
) -> tuple[str, float, str]:
    """The backend-specific "compute" bucket: (label, seconds, color).

    - ``mlp``  → "Training", Σ per-trial ``train/total_duration_s``.
    - ``lut``  → "Fill LUT", Σ per-trial ``lut/fill_duration_s``.
    - ``pysr`` → "Fit expression", the run-level ``sweep.fit_duration_s``.
    """
    backend = (run.backend or "mlp").lower()
    if backend == "lut":
        total = sum(
            float(ws.get("lut/fill_duration_s") or 0.0)
            for ws in wandb_summaries.values()
        )
        return "Fill LUT", total, "#2563eb"
    if backend == "pysr":
        return "Fit expression", fit_duration, "#2563eb"
    total = sum(
        float(ws.get("train/total_duration_s") or ws.get("train/duration_s") or 0.0)
        for ws in wandb_summaries.values()
    )
    return "Training", total, "#2563eb"


def make_duration_breakdown_figure(
    run: RunData, selected_id: str | None = None
) -> go.Figure:
    """Horizontal stacked bar: collection | trial generation | compute | evaluation | other.

    The "compute" segment is backend-specific: MLP training, the LUT fill, or
    the PySR fit (see ``_compute_segment``).
    """
    total = None
    trial_gen = 0.0
    fit_duration = 0.0
    try:
        with open(run.run_dir / "summary.json") as f:
            _s = json.load(f)
            total = _s.get("total_duration_s")
            sweep = _s.get("sweep") or {}
            trial_gen = float(sweep.get("trial_generation_duration_s") or 0.0)
            fit_duration = float(sweep.get("fit_duration_s") or 0.0)
    except Exception:
        pass

    collection = (
        (run.dataset_stats.collection_duration_s or 0.0) if run.dataset_stats else 0.0
    )

    wandb_summaries = _load_trial_wandb_summaries(run)
    compute_label, compute_total, compute_color = _compute_segment(
        run, wandb_summaries, fit_duration
    )
    eval_total = 0.0
    for ws in wandb_summaries.values():
        eval_total += float(ws.get("eval/total_duration_s") or 0.0)

    known = collection + trial_gen + compute_total + eval_total
    other = max(0.0, (total or known) - known) if total is not None else 0.0
    grand = collection + trial_gen + compute_total + eval_total + other or 1.0

    def _pct(v: float) -> str:
        return f"{v / grand * 100:.1f}%"

    def _hms(v: float) -> str:
        h = int(v // 3600)
        m = int((v % 3600) // 60)
        s = v % 60
        if h:
            return f"{h}h {m}m {s:.0f}s"
        if m:
            return f"{m}m {s:.0f}s"
        return f"{s:.1f}s"

    segments = [
        ("Collection", collection, "#16a34a"),
        ("Trial generation", trial_gen, "#8b5cf6"),
        (compute_label, compute_total, compute_color),
        ("Evaluation", eval_total, "#f59e0b"),
        ("Other", other, "#9ca3af"),
    ]

    total_seconds = total if total is not None else grand
    axis_title, axis_scale = _duration_axis_unit(total_seconds)

    fig = go.Figure()
    for label, value, color in segments:
        if value <= 0:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                x=[value / axis_scale],
                y=["Run duration"],
                orientation="h",
                marker_color=color,
                hovertemplate=(
                    f"<b>{label}</b><br>{_hms(value)}<br>{_pct(value)}<extra></extra>"
                ),
                text=f"{label}<br>{_hms(value)} ({_pct(value)})",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=11, color="#fff"),
            )
        )

    n_trials = len(run.trials)
    subtitle = f"total {_hms(total or grand)}  ·  {n_trials} trial{'s' if n_trials != 1 else ''}"
    if not wandb_summaries:
        subtitle += (
            "  ·  (W&B summaries not found — training/eval durations unavailable)"
        )

    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=160,
        title=dict(
            text=subtitle, font=dict(size=11, color=C_TEXT_MUTED), x=0, xanchor="left"
        ),
        xaxis=dict(
            title=dict(text=axis_title, standoff=18),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#f0f0f0",
        ),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=-0.42, yanchor="top", font=dict(size=11)),
        showlegend=True,
        uirevision=run.run_id,
        margin=dict(l=10, r=10, t=36, b=40),
    )
    return fig


# Fine CPU-profile regions (logged by train_model as
# cpu_profile/train/<region>/total_s) in stacked-plot order, with display
# labels and colors.
_CPU_PROFILE_REGIONS: list[tuple[str, str, str]] = [
    ("permutation", "Permutation", "#16a34a"),
    ("record_cmd", "Record cmd", "#2563eb"),
    ("train_dispatch", "Train dispatch + readback", "#7c3aed"),
    ("validation", "Validation + readback", "#f59e0b"),
    ("early_stopping", "Early stopping", "#db2777"),
    ("aggregate_region_means", "Aggregate GPU regions", "#0891b2"),
    ("wandb_log", "W&B log (metrics)", "#65a30d"),
    ("profile_log", "W&B log (profile)", "#9333ea"),
]


def make_training_cpu_breakdown_figure(run: RunData, *, scope: str) -> go.Figure:
    """Stacked bar of the fine per-region CPU totals inside training.

    ``scope`` is ``"sum"`` (region totals summed across every trial, mirroring
    the top-level duration plot) or ``"best"`` (the run's best trial only).
    "Other" = training wall-clock total − Σ measured regions, so a small Other
    means the regions account for the epoch CPU time.
    """
    wandb_summaries = _load_trial_wandb_summaries(run)

    if scope == "best":
        target = run.best_trial_id or (run.trials[0].trial_id if run.trials else None)
        summaries = (
            {target: wandb_summaries[target]} if target in wandb_summaries else {}
        )
        title_scope = f"best trial · {target}" if target else "best trial"
    else:
        summaries = wandb_summaries
        title_scope = f"summed over {len(summaries)} trial(s)"

    region_totals: dict[str, float] = {key: 0.0 for key, _, _ in _CPU_PROFILE_REGIONS}
    training_total = 0.0
    for ws in summaries.values():
        training_total += float(
            ws.get("train/total_duration_s") or ws.get("train/duration_s") or 0.0
        )
        for key, _, _ in _CPU_PROFILE_REGIONS:
            region_totals[key] += float(
                ws.get(f"cpu_profile/train/{key}/total_s") or 0.0
            )

    measured = sum(region_totals.values())
    other = max(0.0, training_total - measured)
    grand = training_total or (measured + other) or 1.0
    axis_title, axis_scale = _duration_axis_unit(grand)

    if measured <= 0.0:
        fig = go.Figure()
        fig.add_annotation(
            text="No CPU profiling data for this run",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=160,
            margin=dict(l=10, r=10, t=36, b=10),
        )
        return fig

    def _pct(v: float) -> str:
        return f"{v / grand * 100:.1f}%"

    def _hms(v: float) -> str:
        m = int(v // 60)
        s = v % 60
        return f"{m}m {s:.0f}s" if m else f"{s:.2f}s"

    segments = _top_duration_segments(
        [
            (label, region_totals[key], color)
            for key, label, color in _CPU_PROFILE_REGIONS
        ]
    )

    fig = go.Figure()
    for label, value, color in segments:
        if value <= 0:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                x=[value / axis_scale],
                y=["Training CPU time"],
                orientation="h",
                marker_color=color,
                hovertemplate=(
                    f"<b>{label}</b><br>{_hms(value)}<br>{_pct(value)}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=170,
        title=dict(
            text=f"training CPU breakdown ({title_scope})  ·  total {_hms(grand)}",
            font=dict(size=11, color=C_TEXT_MUTED),
            x=0,
            xanchor="left",
        ),
        xaxis=dict(
            title=dict(text=axis_title, standoff=18),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#f0f0f0",
        ),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=-0.48, yanchor="top", font=dict(size=10)),
        showlegend=True,
        uirevision=run.run_id,
        margin=dict(l=10, r=10, t=36, b=48),
    )
    return fig
