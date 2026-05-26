"""Hyperparameter-optimisation abstraction layer.

Exposes one protocol :class:`OptimizerBackend` with two implementations
(W&B sweeps, Ax adaptive experimentation) and a backend-agnostic
:func:`run_hpo` driver that calls a user-supplied per-trial body.

The pipeline backbones (MLP, LUT, ...) build an :class:`HpoSpec` from
the pipeline config and call :func:`run_hpo` with their trial body —
they no longer touch W&B or Ax directly.
"""

from __future__ import annotations

from .base import (
    HpoSpec,
    OptimizerBackend,
    TrialContext,
    TrialOutcome,
    TrialSuggestion,
)
from .parameters import ParameterSpec, parse_parameters
from .constraints import ConstraintsSpec, OutcomeConstraint, ParameterConstraint
from .runner import HpoResult, TrialFn, build_optimizer, run_hpo

__all__ = [
    "ConstraintsSpec",
    "HpoResult",
    "HpoSpec",
    "OptimizerBackend",
    "OutcomeConstraint",
    "ParameterConstraint",
    "ParameterSpec",
    "TrialContext",
    "TrialFn",
    "TrialOutcome",
    "TrialSuggestion",
    "build_optimizer",
    "parse_parameters",
    "run_hpo",
]
