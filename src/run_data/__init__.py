"""Framework-agnostic data layer for surrogate pipeline run outputs.

Usage:
    from run_data import load_run, load_output_index, RunData
"""

from __future__ import annotations

from .config import extract_model_section, extract_objective_dict
from .index import load_output_index
from .labels import best_trial_of, resolve_trial, run_label, trial_by_id
from .models import (
    DatasetStats,
    OutputIndexData,
    RunData,
    RunIndexData,
    SuiteIndexData,
    TrainingHistory,
    TrialData,
)
from .objective import is_multi_objective, objective_mode, score_objective
from .run import ensure_training_history, load_run

__all__ = [
    "load_run",
    "ensure_training_history",
    "load_output_index",
    "RunData",
    "RunIndexData",
    "SuiteIndexData",
    "OutputIndexData",
    "TrialData",
    "DatasetStats",
    "TrainingHistory",
    "extract_objective_dict",
    "extract_model_section",
    "objective_mode",
    "is_multi_objective",
    "score_objective",
    "run_label",
    "best_trial_of",
    "trial_by_id",
    "resolve_trial",
]
