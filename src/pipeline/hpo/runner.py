"""Optimizer-agnostic HPO driver.

:func:`run_hpo` owns the trial loop: it polls the backend for a
suggestion, opens a W&B run for logging, calls the user-supplied trial
body, lets the body fill the W&B summary, and reports the outcome back
to the backend. The trial body never touches Ax or W&B's sweep
machinery directly.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from common.CpuProfiler import CpuProfiler, ProfileLevel
from common.Logger import LogCategory

from ..errors import PipelineError, TrialFailure
from ..runtime import log
from .ax_backend import AxBackend
from .base import (
    HpoSpec,
    OptimizerBackend,
    TrialContext,
    TrialOutcome,
    TrialSuggestion,
)
from .logging_wandb import wandb_trial_logger
from .wandb_backend import WandbBackend

# Trial body signature. The body receives the suggestion + a ctx that already
# has an open ``wandb_run`` and returns a fully-populated TrialOutcome.
TrialFn = Callable[[TrialSuggestion, TrialContext], TrialOutcome]


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def build_optimizer(spec: HpoSpec) -> OptimizerBackend:
    if spec.optimizer == "wandb":
        return WandbBackend()
    if spec.optimizer == "ax":
        return AxBackend()
    raise PipelineError(f"Unknown optimizer '{spec.optimizer}'. Valid: 'wandb', 'ax'.")


# ---------------------------------------------------------------------------
# Public driver
# ---------------------------------------------------------------------------


def run_hpo(
    *,
    spec: HpoSpec,
    ctx: TrialContext,
    trial_fn: TrialFn,
    backend_name: str,
) -> "HpoResult":
    """Run all trials for one HPO budget. Returns a structured result.

    ``backend_name`` is the model backend label (mlp / lut / ...). The
    optimizer backend is selected via ``spec.optimizer`` and is independent
    of the model backend.
    """
    logger = log()
    ctx.paths.sweep.mkdir(exist_ok=True)
    ctx.paths.trials.mkdir(exist_ok=True)

    optimizer = build_optimizer(spec)
    optimizer.initialize(spec, ctx)

    sweep_owned = getattr(optimizer, "sweep_owned", False)
    group = _trial_group(spec, ctx)

    # Run-level CPU profiler for optimizer overhead ("trial generation"). Gated
    # by the configured level — a no-op when off, so the loop pays nothing.
    cpu = CpuProfiler(level=ctx.pipeline_cfg.profiling.cpu_level)

    outcomes: list[TrialOutcome] = []
    start = time.time()
    trial_count = 0

    logger.info(
        f"HPO start: optimizer={spec.optimizer} strategy={spec.strategy} "
        f"trials={spec.trials} mode={spec.objective_mode} "
        f"constraints={'yes' if not spec.constraints.empty else 'no'}",
        category=LogCategory.TRAINING,
    )

    try:
        while True:
            with cpu.region("trial_proposal", level=ProfileLevel.COARSE):
                suggestion = optimizer.next_trial()
            if suggestion is None:
                break
            trial_count += 1
            outcome = _run_one_trial(
                suggestion=suggestion,
                ctx=ctx,
                trial_fn=trial_fn,
                spec=spec,
                sweep_owned=sweep_owned,
                group=group,
                trial_index=trial_count,
            )
            with cpu.region("trial_report", level=ProfileLevel.COARSE):
                optimizer.report(outcome)
            outcomes.append(outcome)
    finally:
        optimizer.finalize()

    duration = time.time() - start
    gen_totals = cpu.totals_s()
    proposal_s = gen_totals.get("trial_proposal", 0.0)
    report_s = gen_totals.get("trial_report", 0.0)
    succeeded = [o for o in outcomes if o.status == "succeeded"]
    best = optimizer.best()
    pareto = optimizer.pareto()

    logger.info(
        f"HPO complete: {len(succeeded)}/{len(outcomes)} trials succeeded "
        f"in {duration:.1f}s.",
        category=LogCategory.TRAINING,
    )

    # Persist the per-trial summary for the dashboard (single + multi-obj).
    _write_trials_summary(ctx.paths.sweep, outcomes)
    if spec.objective_mode == "multi":
        _write_pareto_frontier(ctx.paths.sweep, pareto)

    return HpoResult(
        backend=backend_name,
        optimizer=spec.optimizer,
        trials=outcomes,
        best_trial_id=best.trial_id if best else None,
        pareto_trial_ids=[o.trial_id for o in pareto],
        total_duration_s=duration,
        trial_generation_duration_s=proposal_s + report_s,
        trial_proposal_duration_s=proposal_s,
        trial_report_duration_s=report_s,
    )


# ---------------------------------------------------------------------------
# Result type — independent of pipeline.surrogate to avoid a circular import.
# Re-exported from pipeline.surrogate so callers see one consistent name.
# ---------------------------------------------------------------------------


@dataclass
class HpoResult:
    backend: str  # model backend ("mlp" / "lut" / ...)
    optimizer: str  # "wandb" | "ax"
    trials: list[TrialOutcome]
    best_trial_id: str | None
    pareto_trial_ids: list[str] = field(default_factory=list)
    total_duration_s: float = 0.0
    # Optimizer overhead summed across trials: next_trial() (proposal) +
    # report() (surrogate update). See run_hpo for the measurement rationale.
    trial_generation_duration_s: float = 0.0
    trial_proposal_duration_s: float = 0.0
    trial_report_duration_s: float = 0.0
    # PySR-only: wall-clock of the single offline fit (one per run, not per
    # trial). Zero for the run_hpo-driven backends (mlp / lut).
    fit_duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _trial_group(spec: HpoSpec, ctx: TrialContext) -> str | None:
    """Pick the W&B group label so every trial in this HPO run clusters.

    For W&B sweeps, the sweep id already groups runs — return None so we
    don't override it. For Ax (and for the fixed-trial fallback) we
    synthesise ``ax-<run-id>`` / ``<run-id>`` so the dashboard can show
    the family.
    """
    if spec.optimizer == "ax":
        return f"ax-{ctx.paths.run_id}"
    if not spec.parameters and not spec.wandb.get("sweep_id"):
        # Fixed-run mode (W&B without sweep params).
        return ctx.paths.run_id
    return None


def _run_one_trial(
    *,
    suggestion: TrialSuggestion,
    ctx: TrialContext,
    trial_fn: TrialFn,
    spec: HpoSpec,
    sweep_owned: bool,
    group: str | None,
    trial_index: int,
) -> TrialOutcome:
    logger = log()
    extra_tags = _trial_tags(spec)

    with wandb_trial_logger(
        suggestion=suggestion,
        ctx=ctx,
        sweep_owned=sweep_owned,
        group=group,
        extra_tags=extra_tags,
    ) as run:
        # For backends that own their run (W&B sweep), the suggestion's
        # trial_id is the W&B run.id by construction. For Ax (and fixed
        # mode), we keep the synthesised id stable across paths even
        # though wandb assigned a different run.id internally.
        if sweep_owned:
            suggestion = TrialSuggestion(
                trial_id=run.id, params=suggestion.params, handle=suggestion.handle
            )
        trial_dir = ctx.paths.trial_dir(suggestion.trial_id)
        trial_dir.mkdir(parents=True, exist_ok=True)
        per_trial_ctx = TrialContext(
            pipeline_cfg=ctx.pipeline_cfg,
            paths=ctx.paths,
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=ctx.inference_shader_path,
            shader_dir=ctx.shader_dir,
            target_info=ctx.target_info,
            dataset_payload=ctx.dataset_payload,
            evaluation_trajectory=ctx.evaluation_trajectory,
            reference_performance=ctx.reference_performance,
            wandb_run=run,
        )

        try:
            outcome = trial_fn(suggestion, per_trial_ctx)
            if outcome.status == "succeeded":
                _decorate_objective_score(outcome, spec)
                _apply_feasibility(outcome, spec)
            _write_run_summary(run, outcome, suggestion, trial_dir, ctx)
        except TrialFailure as exc:
            outcome = _failure_outcome(suggestion, str(exc), trial_dir)
            _write_run_summary(run, outcome, suggestion, trial_dir, ctx)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            logger.error(
                f"[trial {suggestion.trial_id}] FAILED — {message}",
                category=LogCategory.COMPILATION,
            )
            outcome = _failure_outcome(suggestion, message, trial_dir)
            _write_run_summary(run, outcome, suggestion, trial_dir, ctx)

    return outcome


def _trial_tags(spec: HpoSpec) -> list[str]:
    if spec.optimizer == "ax":
        return ["ax-trial", f"ax-{spec.strategy}"]
    if not spec.parameters and not spec.wandb.get("sweep_id"):
        return ["fixed-trial"]
    return ["sweep-trial"]


def _decorate_objective_score(outcome: TrialOutcome, spec: HpoSpec) -> None:
    if spec.objective_mode != "single" or spec.objective is None:
        return
    if "objective_score" in outcome.metrics:
        return
    error = float(outcome.metrics.get("error", float("inf")))
    speedup = float(outcome.metrics.get("speedup", 0.0))
    outcome.metrics["objective_score"] = float(spec.objective.evaluate(error, speedup))


def _apply_feasibility(outcome: TrialOutcome, spec: HpoSpec) -> None:
    """Downgrade a finished trial to ``constraint_violated`` if it is infeasible.

    Runs after :func:`_decorate_objective_score` so ``objective_score`` is
    available for a ``score_min`` constraint.
    """
    if spec.constraints.empty:
        return
    violations = spec.constraints.violations(outcome.metrics)
    if violations:
        outcome.status = "constraint_violated"
        outcome.extra["violated_constraints"] = violations


def _failure_outcome(
    suggestion: TrialSuggestion, message: str, trial_dir: Path
) -> TrialOutcome:
    (trial_dir / "error.txt").write_text(message, encoding="utf-8")
    return TrialOutcome(
        trial_id=suggestion.trial_id,
        status="error",
        error_message=message,
        extra={"error": message},
    )


def _write_run_summary(
    run: Any,
    outcome: TrialOutcome,
    suggestion: TrialSuggestion,
    trial_dir: Path,
    ctx: TrialContext,
) -> None:
    pipeline_cfg = ctx.pipeline_cfg
    run.summary["trial/dir"] = str(trial_dir)
    run.summary["trial/id"] = outcome.trial_id
    run.summary["trial/shader_id"] = pipeline_cfg.shader_id
    run.summary["trial/target_function"] = pipeline_cfg.target_function
    run.summary["status"] = outcome.status
    if outcome.status == "error":
        run.summary["error"] = outcome.error_message or "unknown"
        return
    # "succeeded" and "constraint_violated" both carry metrics; log them so the
    # infeasible trial is still plottable. ``feasible`` flags which is which.
    run.summary["feasible"] = outcome.status == "succeeded"
    if outcome.status == "constraint_violated":
        run.summary["violated_constraints"] = outcome.extra.get(
            "violated_constraints", []
        )
    metrics = outcome.metrics
    if "error" in metrics:
        run.summary["eval/error_mean"] = float(metrics["error"])
    if "speedup" in metrics:
        run.summary["eval/speedup_ratio"] = float(metrics["speedup"])
    if "objective_score" in metrics:
        run.summary["eval/objective_score"] = float(metrics["objective_score"])
    for k, v in metrics.items():
        if k in ("error", "speedup", "objective_score"):
            continue
        try:
            run.summary[f"eval/{k}"] = float(v)
        except (TypeError, ValueError):
            run.summary[f"eval/{k}"] = v


def _write_trials_summary(sweep_dir: Path, outcomes: list[TrialOutcome]) -> None:
    payload = {
        "trials": [
            {
                "trial_id": o.trial_id,
                "status": o.status,
                "metrics": o.metrics,
                "extra": o.extra,
                "error_message": o.error_message,
            }
            for o in outcomes
        ]
    }
    (sweep_dir / "trials.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def _write_pareto_frontier(sweep_dir: Path, pareto: list[TrialOutcome]) -> None:
    """Canonical multi-objective frontier file (empty entries if none feasible)."""
    payload = {
        "entries": [
            {"trial_id": o.trial_id, "metrics": o.metrics, "extra": o.extra}
            for o in pareto
        ]
    }
    (sweep_dir / "pareto_frontier.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
