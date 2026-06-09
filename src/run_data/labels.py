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
