"""Small text formatters, status/metric labels and badges shared across views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dash import html
from pipeline.objectives import build_objective

from ..theme import C_ACCENT


def _metric_short_label(metric_name: str | None) -> str | None:
    """Return a short uppercase tag for the configured texture metric.

    `mse_gpu` / `mse_cpu` → `MSE`, `flip_gpu` / `flip_cpu` → `FLIP`. Returns
    None when no metric is known so callers can decide on a fallback.
    """
    if not metric_name:
        return None
    head = metric_name.split("_", 1)[0].strip().upper()
    return head or None


_METHOD_LABELS = {"bayes": "BO", "random": "RNG", "grid": "GRID"}
_OPT_LABELS = {"wandb": "W&B", "ax": "Ax"}


def _method_label(strategy: str | None, objective_mode: str | None) -> str:
    base = _METHOD_LABELS.get((strategy or "").lower(), (strategy or "").upper() or "—")
    if base == "BO" and (objective_mode or "").lower() == "multi":
        return "MOBO"
    return base


def _optimizer_label(optimizer: str | None) -> str:
    return _OPT_LABELS.get((optimizer or "").lower(), optimizer or "—")


def _fmt_objective(obj: Any, metric_name: str | None = None) -> str:
    if obj is None:
        return "—"
    if isinstance(obj, dict):
        name = str(obj.get("name") or "")
        k_val = float(obj.get("k") or 50.0)
    else:
        name = str(obj) if obj else ""
        k_val = 50.0
    if not name:
        return "—"
    try:
        objective = build_objective(name, {"k": k_val})
    except ValueError:
        return name
    metric_tag = _metric_short_label(metric_name)
    suffix = f"  ·  {metric_tag}" if metric_tag else ""
    return f"{objective.equation}{suffix}"


def _has_constraints(run: Any) -> bool:
    return any(
        getattr(run, key, None) is not None
        for key in ("speedup_min", "error_max", "score_min")
    )


def _fmt_constraints(run: Any) -> str:
    """'speedup ≥ 1.0 · error ≤ 0.01 · score ≥ 0.5' for the active constraints."""
    parts: list[str] = []
    sp = getattr(run, "speedup_min", None)
    er = getattr(run, "error_max", None)
    sc = getattr(run, "score_min", None)
    if sp is not None:
        parts.append(f"speedup ≥ {sp:g}")
    if er is not None:
        parts.append(f"error ≤ {er:g}")
    if sc is not None:
        parts.append(f"score ≥ {sc:g}")
    return " · ".join(parts)


def _objective_cell(run: Any) -> str:
    """'<METHOD>[ constrained] (<OPT>) : <formula>' — formula omitted for multi.

    Legacy runs without hpo.{strategy,optimizer} fall back to just the formula
    so the cell doesn't read "— (—) : <formula>".
    """
    strategy = getattr(run, "strategy", None)
    optimizer = getattr(run, "optimizer", None)
    objective_mode = getattr(run, "objective_mode", None)

    formula = _fmt_objective(
        {
            "name": getattr(run, "objective_name", None),
            "k": getattr(run, "objective_k", 50.0),
        },
        None,
    )

    if not strategy and not optimizer:
        return (
            formula
            if (objective_mode or "").lower() != "multi"
            else "(multi-objective)"
        )

    parts = [_method_label(strategy, objective_mode)]
    if _has_constraints(run):
        parts.append("constrained")
    parts.append(f"({_optimizer_label(optimizer)})")
    head = " ".join(parts)
    if (objective_mode or "").lower() == "multi":
        return head
    return f"{head} : {formula}"


def _fmt_duration(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}s"


_STATUS_LABELS = {
    "succeeded": "Succeeded",
    "success": "Succeeded",
    "constraint_violated": "Constraint violated",
    "error": "Error",
    "failure": "Error",
    "remote": "Remote",
}


def _fmt_status(value: str) -> str:
    return _STATUS_LABELS.get((value or "").lower(), (value or "").capitalize())


def _fmt_count(value: int | float | None) -> str:
    return "—" if value is None else f"{int(value):,}"


def _fmt_interval(value: Any) -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return "—"

    start, end = value
    if start is None or end is None:
        return "—"
    if start == end:
        return f"point {_fmt_duration(float(start))}"
    return f"{_fmt_duration(float(start))} – {_fmt_duration(float(end))}"


def _fmt_scalar(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _fmt_config_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt_scalar(item) for item in value)
    return _fmt_scalar(value)


def _fmt_range_value(min_value: Any, max_value: Any) -> str:
    if min_value is None or max_value is None:
        return "—"
    if min_value == max_value:
        return _fmt_scalar(min_value)
    return f"{_fmt_scalar(min_value)} – {_fmt_scalar(max_value)}"


_BACKEND_BADGES = {
    "mlp": {"icon": "🧠", "label": "MLP", "background": "#e8f0fe", "color": "#1d4ed8"},
    "lut": {"icon": "📊", "label": "LUT", "background": "#fff4db", "color": "#b45309"},
    "pysr": {
        "icon": "🔣",
        "label": "PySR",
        "background": "#ecfdf5",
        "color": "#047857",
    },
}


def _remote_badge() -> html.Span:
    return html.Span(
        "☁ Remote",
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "padding": "3px 10px",
            "borderRadius": "999px",
            "fontSize": "12px",
            "fontWeight": "700",
            "background": "#e0f2fe",
            "color": "#0369a1",
        },
    )


def _backend_badge(backend: str) -> html.Span:
    meta = _BACKEND_BADGES.get(
        backend.lower(),
        {
            "icon": "⚙️",
            "label": backend.upper() if backend else "BACKEND",
            "background": "#f3f4f6",
            "color": "#374151",
        },
    )
    return html.Span(
        f"{meta['icon']} {meta['label']}",
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "gap": "6px",
            "padding": "3px 10px",
            "borderRadius": "999px",
            "fontSize": "12px",
            "fontWeight": "700",
            "background": meta["background"],
            "color": meta["color"],
        },
    )


def _relative_run_path(run_dir: Path) -> str:
    try:
        return str(run_dir.relative_to(Path.cwd()))
    except ValueError:
        return str(run_dir)
