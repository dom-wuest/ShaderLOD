"""Objective-mode helpers — the primary single- vs multi-objective axis.

Plotting and dashboard code should branch on these (not on ``run.backend``) when
deciding whether a per-trial scalar objective exists.
"""

from __future__ import annotations

from typing import Any

from pipeline.objectives import build_objective

from .config import extract_objective_dict


def objective_mode(run: Any) -> str:
    """Return ``"single"`` | ``"multi"`` for a RunData/RunIndexData."""
    return (getattr(run, "objective_mode", None) or "single").lower()


def is_multi_objective(run: Any) -> bool:
    return objective_mode(run) == "multi"


def score_objective(run: Any) -> Any:
    """Build the scalar objective for a single-objective run, or None.

    Returns None for multi-objective runs (no single scalar formula) and for
    runs whose config carries no usable objective.
    """
    if is_multi_objective(run):
        return None
    obj = extract_objective_dict(run.config)
    if not obj:
        return None
    try:
        return build_objective(
            str(obj.get("name") or "neg_error"), {"k": float(obj.get("k") or 50.0)}
        )
    except Exception:
        return None
