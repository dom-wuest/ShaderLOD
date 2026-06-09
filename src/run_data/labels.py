"""Small framework-free run/trial selectors shared by plots and dashboard."""

from __future__ import annotations

from typing import Any

from .models import RunData


def run_label(run: RunData) -> str:
    """Human-readable label for a run (its ``name``, falling back to ``run_id``)."""
    return run.name or run.run_id


def best_trial_of(run: RunData) -> Any:
    """The run's own best trial (by its own objective), or the first trial."""
    bt = next((t for t in run.trials if t.trial_id == run.best_trial_id), None)
    if bt is None and run.trials:
        bt = run.trials[0]
    return bt


def trial_by_id(run: RunData, trial_id: str | None) -> Any:
    """The trial with ``trial_id``, or None."""
    if not trial_id:
        return None
    return next((t for t in run.trials if t.trial_id == trial_id), None)


def resolve_trial(run: RunData, run_idx: int, sel_map: dict | None) -> Any:
    """Selected trial for ``run_idx`` (``sel_map`` has string keys), else best trial."""
    trial = trial_by_id(run, (sel_map or {}).get(str(run_idx)))
    return trial if trial is not None else best_trial_of(run)
