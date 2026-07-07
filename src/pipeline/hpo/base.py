"""Core types for the HPO abstraction layer.

Backends (W&B, Ax) all implement :class:`OptimizerBackend`. The runner
calls :meth:`next_trial`/:meth:`report` in a loop and threads each
suggestion through a user-supplied trial body that does the actual
model build / train / evaluate work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:  # pragma: no cover — import only for typing
    from ..objectives import ScalarObjective
    from .constraints import ConstraintsSpec
    from .parameters import ParameterSpec


# ---------------------------------------------------------------------------
# Suggestion / outcome
# ---------------------------------------------------------------------------


@dataclass
class TrialSuggestion:
    """One trial proposal from the optimizer.

    ``params`` holds the raw values the backend proposed (already typed
    correctly per :class:`ParameterSpec`). The trial body is responsible
    for merging these over the model defaults.
    """

    trial_id: str
    params: dict[str, Any]
    # Optimizer-internal handle (e.g. Ax trial_index) used by the backend
    # to correlate ``report()`` back to ``next_trial()``. Opaque to callers.
    handle: Any = None


@dataclass
class TrialOutcome:
    """Result of one trial.

    On success, ``metrics`` must contain ``"error"`` and ``"speedup"``;
    the runner adds ``"objective_score"`` for single-objective mode.

    ``status`` is one of:

    - ``"succeeded"`` — finished evaluation, all constraints satisfied.
      Eligible for best-trial selection and the Pareto frontier.
    - ``"constraint_violated"`` — finished evaluation (metrics present) but
      violates ≥1 outcome constraint. Excluded from best/Pareto, still plottable.
    - ``"error"`` — technical crash / compile error; no metrics.

    The trial body only ever returns ``"succeeded"`` or raises; the runner
    downgrades to ``"constraint_violated"`` (post-feasibility check) or builds
    an ``"error"`` outcome from the exception.
    """

    trial_id: str
    status: str  # "succeeded" | "constraint_violated" | "error"
    metrics: dict[str, float] = field(default_factory=dict)
    error_message: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pareto frontier (multi-objective) — optimizer-agnostic
# ---------------------------------------------------------------------------


def pareto_frontier(outcomes: list["TrialOutcome"]) -> list["TrialOutcome"]:
    """Feasible non-dominated set over *minimise error, maximise speedup*.

    Only ``status == "succeeded"`` (feasible) trials are considered. A trial is
    dominated when another feasible trial is at least as good on both axes and
    strictly better on at least one. Returns the survivors in input order.

    Computed from observed metrics rather than via Ax's
    ``get_pareto_frontier`` because the latter returns an empty frontier when an
    outcome constraint references a metric that is also an objective (e.g.
    ``speedup >= 1.0`` with a maximise-speedup objective).
    """
    feasible = [o for o in outcomes if o.status == "succeeded"]

    def dominates(a: "TrialOutcome", b: "TrialOutcome") -> bool:
        a_err = float(a.metrics.get("error", float("inf")))
        a_spd = float(a.metrics.get("speedup", float("-inf")))
        b_err = float(b.metrics.get("error", float("inf")))
        b_spd = float(b.metrics.get("speedup", float("-inf")))
        no_worse = a_err <= b_err and a_spd >= b_spd
        strictly_better = a_err < b_err or a_spd > b_spd
        return no_worse and strictly_better

    return [
        cand
        for cand in feasible
        if not any(other is not cand and dominates(other, cand) for other in feasible)
    ]


# ---------------------------------------------------------------------------
# Spec the runner hands to the backend
# ---------------------------------------------------------------------------


@dataclass
class HpoSpec:
    """All optimizer-relevant information for one HPO run.

    Decoupled from :class:`PipelineConfig` so backends do not need to
    walk the pipeline schema. Built by :func:`pipeline.hpo.runner.build_spec`.
    """

    optimizer: str  # "wandb" | "ax"
    strategy: str  # "bayes" | "random" | "grid"
    trials: int
    parameters: list["ParameterSpec"]
    # Objective mode: "single" (scalar score) or "multi" (raw error+speedup).
    objective_mode: str
    # When ``objective_mode == "single"``, the formula picked from
    # :mod:`pipeline.objectives`. None for "multi".
    objective: Optional["ScalarObjective"]
    constraints: "ConstraintsSpec"
    # Backend-specific knob bags. Optimizers ignore the section they don't own.
    wandb: dict[str, Any] = field(default_factory=dict)
    ax: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Per-trial context handed to the body
# ---------------------------------------------------------------------------


@dataclass
class TrialContext:
    """Everything the trial body needs that doesn't come from the optimizer.

    Built once per pipeline run and threaded through each trial; the
    runner replaces ``wandb_run`` per trial so the body can log directly.
    """

    pipeline_cfg: Any  # PipelineConfig — typed as Any to avoid a cycle.
    paths: Any  # RunPaths
    device: Any
    shader_config: Any
    canonical_shader_path: Path
    inference_shader_path: Path
    shader_dir: Path
    target_info: Any
    dataset_payload: Any
    evaluation_trajectory: Any
    # training_loop.evaluation.ReferencePerformance — the shared once-per-run
    # reference timing every trial reuses as its speedup denominator.
    reference_performance: Any = None
    wandb_run: Any = None  # set per-trial by the runner


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------


class OptimizerBackend(Protocol):
    """Optimizer-agnostic interface used by :func:`run_hpo`."""

    name: str  # "wandb" | "ax"

    def initialize(self, spec: HpoSpec, ctx: TrialContext) -> None:
        """Configure the underlying optimizer. Called once at the start."""

    def next_trial(self) -> Optional[TrialSuggestion]:
        """Return the next suggestion, or ``None`` when the budget is exhausted."""

    def report(self, outcome: TrialOutcome) -> None:
        """Hand the trial's outcome back to the optimizer."""

    def best(self) -> Optional[TrialOutcome]:
        """Return the best trial seen so far (single-obj) or representative point."""

    def pareto(self) -> list[TrialOutcome]:
        """Multi-objective only — return the Pareto frontier (else ``[]``)."""

    def finalize(self) -> None:
        """Flush any pending writes (e.g. ``pareto_frontier.json``)."""
