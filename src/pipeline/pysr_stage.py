"""PySR surrogate backend.

A single ``pysr.fit`` on the collected dataset already yields a whole Pareto
front of expressions trading data-fit accuracy against complexity. This stage
treats **each Pareto-optimal expression as one trial**: it transpiles the
expression to Slang, generates a per-candidate inference shader (trial-id in the
filename so slangpy's module cache stays distinct), renders it against the
canonical shader via the shared evaluation step, and records ``(error,
speedup)``. The run-level output mirrors an MLP MOBO sweep — one trial folder
per candidate plus a Pareto frontier in ``summary.json``.

Unlike MLP/LUT this does **not** go through :func:`pipeline.hpo.run_hpo` (that
drives an online wandb/ax optimizer). PySR is an offline enumerate flow, so the
stage runs its own candidate loop while reusing the shared helpers
(:func:`wandb_trial_logger`, :func:`pareto_frontier`, :func:`run_evaluation`).

The fit / front-extraction / candidate-enumeration helpers are kept separate so
a future outer loop (warm_start + option updates, or HPO over options) can build
the regressor once and refit — see the project notes.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy

from common.Logger import LogCategory
from shader_parsing.generator import ShaderVariantGenerator
from shader_parsing.pysr_transpile import UnsupportedExpressionError, sympy_to_slang

from .config import PipelineConfig, PySRDefaults
from .dataset_stage import DatasetPayload
from .errors import PipelineError, TrialFailure
from .evaluation_stage import run_evaluation
from .hpo import HpoResult, TrialContext, TrialOutcome, TrialSuggestion
from .hpo.base import pareto_frontier
from .hpo.logging_wandb import wandb_trial_logger
from .objectives import build_objective
from .runtime import log
from .surrogate import ModelContext


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------


@dataclass
class _OutputPick:
    """One PySR expression chosen for one output column."""

    output_index: int
    complexity: int
    loss: float
    score: float
    equation: str
    sympy_expr: Any  # sympy.Expr


@dataclass
class _Candidate:
    trial_id: str
    picks: list[_OutputPick]  # one per output float, in expand_outputs() order

    @property
    def total_complexity(self) -> int:
        return int(sum(p.complexity for p in self.picks))

    @property
    def total_loss(self) -> float:
        return float(sum(p.loss for p in self.picks))


# ---------------------------------------------------------------------------
# Fit + front extraction + candidate enumeration (model-light, unit-testable)
# ---------------------------------------------------------------------------


# Operators whose faithful Slang transpilation needs a SymPy class that PySR's
# default export does not produce, and/or a Julia inline definition:
#   - min/max export to ``Piecewise`` by default; redirect to ``Min``/``Max`` so
#     the transpiler emits Slang ``min``/``max``.
#   - frac is not a native Julia op, so it needs both an inline definition and a
#     SymPy mapping (PySR rejects custom operators without one).
_PYSR_SYMPY_OVERRIDES: dict[str, Any] = {
    "min": sympy.Min,
    "max": sympy.Max,
    "frac": sympy.frac,
}
_PYSR_INLINE_DEFS: dict[str, str] = {
    "frac": "frac(x) = x - floor(x)",
}


def _prepare_pysr_operators(
    binary_operators: list[str],
    unary_operators: list[str],
    user_extra_sympy_mappings: dict[str, Any] | None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Expand friendly operator names into what ``PySRRegressor`` expects.

    Returns ``(binary_ops, unary_ops, extra_sympy_mappings)``:

    * ``unary_ops`` has any ``frac`` replaced by its Julia inline definition
      (``frac(x) = x - floor(x)``); binary ops pass through unchanged.
    * ``extra_sympy_mappings`` registers the SymPy overrides for every configured
      operator in :data:`_PYSR_SYMPY_OVERRIDES` (so exported expressions use the
      class the transpiler understands), with any user-supplied mappings merged
      on top so the user always wins.

    Pure and PySR-free so it is unit-testable without booting Julia.
    """
    configured = set(binary_operators) | set(unary_operators)

    unary_ops = [_PYSR_INLINE_DEFS.get(op, op) for op in unary_operators]
    binary_ops = [_PYSR_INLINE_DEFS.get(op, op) for op in binary_operators]

    extra_sympy_mappings: dict[str, Any] = {
        op: fn for op, fn in _PYSR_SYMPY_OVERRIDES.items() if op in configured
    }
    if user_extra_sympy_mappings:
        extra_sympy_mappings.update(user_extra_sympy_mappings)

    return binary_ops, unary_ops, extra_sympy_mappings


def build_regressor(defaults: PySRDefaults, output_dir: Path) -> Any:
    """Construct a :class:`PySRRegressor` from the config defaults.

    Kept separate from the fit so a future warm_start/HPO loop can build once
    and refit with adjusted options.
    """
    from pysr import PySRRegressor  # local import: heavy (boots Julia)

    # An escape-hatch extra_sympy_mappings may live in extra_options; pull it out
    # so it merges with our operator overrides instead of clobbering them.
    extra_options = dict(defaults.extra_options)
    user_sympy_mappings = extra_options.pop("extra_sympy_mappings", None)

    binary_ops, unary_ops, extra_sympy_mappings = _prepare_pysr_operators(
        list(defaults.binary_operators),
        list(defaults.unary_operators),
        user_sympy_mappings,
    )

    kwargs: dict[str, Any] = dict(
        niterations=defaults.niterations,
        populations=defaults.populations,
        population_size=defaults.population_size,
        ncycles_per_iteration=defaults.ncycles_per_iteration,
        maxsize=defaults.maxsize,
        parsimony=defaults.parsimony,
        model_selection=defaults.model_selection,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        output_directory=str(output_dir),
        temp_equation_file=False,
        progress=False,
        verbosity=0,
    )
    if extra_sympy_mappings:
        kwargs["extra_sympy_mappings"] = extra_sympy_mappings
    if defaults.maxdepth is not None:
        kwargs["maxdepth"] = defaults.maxdepth
    # Per-operator costs are keyed by the *friendly* operator name — that also
    # holds for ops rewritten into a Julia inline definition above (``frac`` stays
    # keyed "frac", not "frac(x) = x - floor(x)").
    if defaults.operator_costs:
        kwargs["complexity_of_operators"] = dict(defaults.operator_costs)
    if defaults.random_state is not None:
        kwargs["random_state"] = defaults.random_state
    if defaults.parallelism is not None:
        kwargs["parallelism"] = defaults.parallelism
    if defaults.deterministic:
        kwargs["deterministic"] = True
    kwargs.update(extra_options)
    return PySRRegressor(**kwargs)


def _subsample(X: np.ndarray, y: np.ndarray, n: int | None, seed: int) -> tuple:
    if n is None or X.shape[0] <= n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=n, replace=False)
    return X[idx], y[idx]


def extract_fronts(model: Any, fan_out: int) -> list[Any]:
    """Normalise ``model.equations_`` to a per-output list of DataFrames."""
    eq = model.equations_
    if isinstance(eq, list):
        if len(eq) != fan_out:
            raise PipelineError(
                f"PySR returned {len(eq)} equation fronts but fan_out={fan_out}."
            )
        return eq
    return [eq]


def _pick_from_row(front: Any, row_pos: int, output_index: int) -> _OutputPick:
    row = front.iloc[row_pos]
    return _OutputPick(
        output_index=output_index,
        complexity=int(row["complexity"]),
        loss=float(row["loss"]),
        score=float(row["score"]),
        equation=str(row["equation"]),
        sympy_expr=row["sympy_format"],
    )


def enumerate_candidates(
    fronts: list[Any],
    *,
    strategy: str,
    max_candidates: int | None,
) -> list[_Candidate]:
    """Combine per-output Pareto fronts into evaluatable candidates.

    - ``rank_align``: candidate k pairs the k-th member of each output's
      complexity-sorted front (count = shortest front). For ``fan_out == 1`` this
      is simply "enumerate the one front".
    - ``best``: one candidate from each output's highest-``score`` (knee) row.
    - ``exhaustive``: reserved — raises until implemented.
    """
    sorted_fronts = [f.sort_values("complexity").reset_index(drop=True) for f in fronts]

    if strategy == "exhaustive":
        raise PipelineError(
            "model.pysr.multi_output_strategy='exhaustive' is not yet implemented; "
            "use 'rank_align' or 'best'."
        )

    if strategy == "best":
        picks = [
            _pick_from_row(f, int(f["score"].to_numpy().argmax()), i)
            for i, f in enumerate(sorted_fronts)
        ]
        candidates = [_Candidate(trial_id="trial_pysr_0000", picks=picks)]
    elif strategy == "rank_align":
        k = min(len(f) for f in sorted_fronts)
        candidates = [
            _Candidate(
                trial_id=f"trial_pysr_{j:04d}",
                picks=[_pick_from_row(f, j, i) for i, f in enumerate(sorted_fronts)],
            )
            for j in range(k)
        ]
    else:  # pragma: no cover — config validation rejects unknown strategies
        raise PipelineError(f"Unknown multi_output_strategy '{strategy}'.")

    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    return candidates


# ---------------------------------------------------------------------------
# Outcome decoration (replicates the runner's objective/feasibility logic)
# ---------------------------------------------------------------------------


def _decorate_and_check(
    outcome: TrialOutcome, objective: Any, constraints: Any
) -> None:
    if outcome.status != "succeeded":
        return
    if objective is not None and "objective_score" not in outcome.metrics:
        error = float(outcome.metrics.get("error", float("inf")))
        speedup = float(outcome.metrics.get("speedup", 0.0))
        outcome.metrics["objective_score"] = float(objective.evaluate(error, speedup))
    if not constraints.empty:
        violations = constraints.violations(outcome.metrics)
        if violations:
            outcome.status = "constraint_violated"
            outcome.extra["violated_constraints"] = violations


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
    payload = {
        "entries": [
            {"trial_id": o.trial_id, "metrics": o.metrics, "extra": o.extra}
            for o in pareto
        ]
    }
    (sweep_dir / "pareto_frontier.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def _pysr_search_stats(
    defaults: PySRDefaults,
    fronts: list[Any],
    outcomes: list[TrialOutcome],
    pareto: list[TrialOutcome],
) -> dict[str, Any]:
    """Run-level PySR statistics for the dashboard overview.

    ``front_sizes`` is the number of Pareto-optimal expressions per output
    dimension; its product is the candidate count an *exhaustive* combine would
    need (vs. the ``rank_align`` count we actually render).

    ``est_expressions_searched`` is a dependency-free order-of-magnitude
    estimate of how many expressions PySR evaluated internally. PySR defines
    ``ncycles_per_iteration`` as "number of total mutations per 10 samples of
    the population, per iteration", and each mutation costs ~one evaluation, so
    the search touches roughly ``niterations × populations ×
    ncycles_per_iteration × population_size / 10`` expressions.
    """
    front_sizes = [int(len(f)) for f in fronts]
    est_searched = int(
        defaults.niterations
        * defaults.populations
        * defaults.ncycles_per_iteration
        * defaults.population_size
        / 10
    )
    return {
        "front_sizes": front_sizes,
        "hall_of_fame_total": int(sum(front_sizes)),
        "exhaustive_combinations": int(math.prod(front_sizes)) if front_sizes else 0,
        "candidates_rendered": len(outcomes),
        "eval_pareto_size": len(pareto),
        "est_expressions_searched": est_searched,
        "est_inputs": {
            "niterations": defaults.niterations,
            "populations": defaults.populations,
            "population_size": defaults.population_size,
            "ncycles_per_iteration": defaults.ncycles_per_iteration,
        },
    }


def _write_pysr_stats(sweep_dir: Path, stats: dict[str, Any]) -> None:
    (sweep_dir / "pysr_stats.json").write_text(
        json.dumps(stats, indent=2, default=str), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Per-candidate evaluation
# ---------------------------------------------------------------------------


def _evaluate_candidate(
    candidate: _Candidate,
    *,
    ctx: ModelContext,
    generator: ShaderVariantGenerator,
    allowed_funcs: set[str],
    run: Any,
) -> TrialOutcome:
    """Transpile + generate + render one candidate. Raises TrialFailure on
    recoverable per-candidate problems so the caller records an ``error`` trial."""
    logger = log()
    pipeline_cfg: PipelineConfig = ctx.config
    target = ctx.target_info
    trial_id = candidate.trial_id
    trial_dir = ctx.paths.trial_dir(trial_id)
    trial_dir.mkdir(parents=True, exist_ok=True)

    # Persist what PySR found for this candidate.
    candidate_record = {
        "trial_id": trial_id,
        "total_complexity": candidate.total_complexity,
        "total_loss": candidate.total_loss,
        "outputs": [
            {
                "output_index": p.output_index,
                "complexity": p.complexity,
                "loss": p.loss,
                "score": p.score,
                "equation": p.equation,
                "sympy": str(p.sympy_expr),
            }
            for p in candidate.picks
        ],
    }
    (trial_dir / "candidate.json").write_text(
        json.dumps(candidate_record, indent=2, default=str), encoding="utf-8"
    )

    # Transpile every output column to Slang (expand_outputs() order).
    try:
        output_expressions = [
            sympy_to_slang(p.sympy_expr, allowed_funcs=allowed_funcs)
            for p in candidate.picks
        ]
    except UnsupportedExpressionError as exc:
        raise TrialFailure(f"expression not Slang-translatable: {exc}") from exc

    inf_shader_path = (
        ctx.paths.shaders / f"{pipeline_cfg.shader_id}_pysr_infer_{trial_id}.slang"
    )
    generator.generate_pysr_inference(
        ctx.canonical_shader_path,
        target,
        inf_shader_path,
        output_expressions=output_expressions,
    )

    run.summary["pysr/complexity"] = candidate.total_complexity
    run.summary["pysr/data_loss"] = candidate.total_loss
    run.summary["pysr/equation"] = " | ".join(p.equation for p in candidate.picks)

    logger.info(
        f"[{trial_id}] complexity={candidate.total_complexity} "
        f"expr={output_expressions[0] if output_expressions else '<none>'}"
        + (" …" if len(output_expressions) > 1 else ""),
        category=LogCategory.TRAINING,
    )

    eval_result = run_evaluation(
        device=ctx.device,
        shader_config=ctx.shader_config,
        canonical_shader_path=ctx.canonical_shader_path,
        inference_shader_path=inf_shader_path,
        render=pipeline_cfg.render,
        eval_config=pipeline_cfg.evaluation,
        trajectory=ctx.evaluation_trajectory,
        attach_inference=lambda _renderer: None,  # expression is inlined; no resources
        output_dir=trial_dir,
        wandb_run=run,
        eval_run_name=trial_id,
        reference_performance=ctx.reference_performance,
    )

    metrics: dict[str, float] = {
        "error": float(eval_result.error_mean),
        "speedup": float(eval_result.speedup_ratio),
        "error_std": float(eval_result.error_std),
        "reference_time_ms_mean": float(eval_result.reference_time_ms_mean),
        "inference_time_ms_mean": float(eval_result.inference_time_ms_mean),
        "complexity": float(candidate.total_complexity),
        "data_loss": candidate.total_loss,
    }
    run.summary["eval/metric_name"] = eval_result.metric_name
    run.summary["eval/error_mean"] = metrics["error"]
    run.summary["eval/speedup_ratio"] = metrics["speedup"]
    run.summary["perf/reference/time_ms_mean"] = metrics["reference_time_ms_mean"]
    run.summary["perf/inference/time_ms_mean"] = metrics["inference_time_ms_mean"]

    logger.info(
        f"[{trial_id}] succeeded — {eval_result.metric_name}={metrics['error']:.6g} "
        f"speedup={metrics['speedup']:.3f}x",
        category=LogCategory.TRAINING,
    )
    return TrialOutcome(
        trial_id=trial_id,
        status="succeeded",
        metrics=metrics,
        extra={
            "complexity": candidate.total_complexity,
            "data_loss": candidate.total_loss,
            "equations": [p.equation for p in candidate.picks],
        },
    )


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------


class PySRStage:
    """Fit one PySR model and evaluate every Pareto-optimal expression."""

    name = "pysr"

    def optimize(self, ctx: ModelContext) -> HpoResult:
        logger = log()
        import wandb

        pipeline_cfg: PipelineConfig = ctx.config
        defaults = pipeline_cfg.model.pysr
        payload: DatasetPayload = ctx.dataset_payload
        ctx.paths.sweep.mkdir(exist_ok=True)
        ctx.paths.trials.mkdir(exist_ok=True)

        fan_in, fan_out = payload.fan_in, payload.fan_out
        seed = pipeline_cfg.dataset.random_seed if pipeline_cfg.dataset else 7

        X = payload.train_array[:, :fan_in].astype(np.float32)
        y = payload.train_array[:, fan_in : fan_in + fan_out].astype(np.float32)
        X, y = _subsample(X, y, defaults.fit_subsample, seed)
        if fan_out == 1:
            y = y.reshape(-1)

        pysr_out_dir = ctx.paths.sweep / "pysr"
        pysr_out_dir.mkdir(exist_ok=True)
        model = build_regressor(defaults, pysr_out_dir)

        # --- Fit (logged to a dedicated W&B run, like dataset collection) ----
        start = time.time()
        wandb_cfg = pipeline_cfg.logging.wandb
        with wandb.init(
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            mode=wandb_cfg.mode,
            dir=str(ctx.paths.root),
            name=f"{ctx.paths.run_id}_pysr_fit",
            tags=list(wandb_cfg.tags) + ["pysr-fit"],
            group=ctx.paths.run_id,
            config={
                "stage": "pysr_fit",
                "fan_in": fan_in,
                "fan_out": fan_out,
                "fit_samples": int(X.shape[0]),
                "niterations": defaults.niterations,
                "binary_operators": defaults.binary_operators,
                "unary_operators": defaults.unary_operators,
                "operator_costs": defaults.operator_costs,
            },
        ) as fit_run:
            logger.info(
                f"PySR fit: {X.shape[0]:,} points, fan_in={fan_in} fan_out={fan_out}, "
                f"niterations={defaults.niterations}",
                category=LogCategory.TRAINING,
            )
            model.fit(X, y)
            fit_duration = time.time() - start

            fronts = extract_fronts(model, fan_out)
            candidates = enumerate_candidates(
                fronts,
                strategy=defaults.multi_output_strategy,
                max_candidates=defaults.max_candidates,
            )
            fit_run.summary["pysr/fit_duration_s"] = fit_duration
            fit_run.summary["pysr/n_candidates"] = len(candidates)
            fit_run.summary["pysr/front_sizes"] = [int(len(f)) for f in fronts]
            self._log_hall_of_fame(fit_run, fronts)
            logger.info(
                f"PySR fit done in {fit_duration:.1f}s — "
                f"{len(candidates)} candidate(s) across {fan_out} output(s).",
                category=LogCategory.TRAINING,
            )

        # --- Evaluate each candidate as its own trial -----------------------
        generator = ShaderVariantGenerator()
        # Include binary op names (min/max/mod) so the transpiler's allowed-set
        # check accepts them alongside the unary intrinsics.
        allowed_funcs = set(defaults.unary_operators) | set(defaults.binary_operators)
        objective = (
            build_objective(
                pipeline_cfg.hpo.objective.formula_name,
                {"k": pipeline_cfg.hpo.objective.formula_k},
            )
            if pipeline_cfg.hpo.objective.mode == "single"
            else None
        )
        constraints = pipeline_cfg.hpo.constraints
        trial_ctx = TrialContext(
            pipeline_cfg=pipeline_cfg,
            paths=ctx.paths,
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=ctx.inference_shader_path,
            shader_dir=ctx.shader_dir,
            target_info=ctx.target_info,
            dataset_payload=payload,
            evaluation_trajectory=ctx.evaluation_trajectory,
            reference_performance=ctx.reference_performance,
        )

        outcomes: list[TrialOutcome] = []
        for candidate in candidates:
            suggestion = TrialSuggestion(
                trial_id=candidate.trial_id,
                params={
                    "complexity": candidate.total_complexity,
                    "equation": " | ".join(p.equation for p in candidate.picks),
                },
            )
            with wandb_trial_logger(
                suggestion=suggestion,
                ctx=trial_ctx,
                sweep_owned=False,
                group=ctx.paths.run_id,
                extra_tags=["pysr-candidate"],
            ) as run:
                trial_dir = ctx.paths.trial_dir(candidate.trial_id)
                # The dashboard maps each wandb run dir back to its trial via
                # this summary field (run dirs use random suffixes). run_hpo
                # sets it for mlp/lut; PySR's own loop must do the same.
                run.summary["trial/id"] = candidate.trial_id
                run.summary["trial/dir"] = str(trial_dir)
                try:
                    outcome = _evaluate_candidate(
                        candidate,
                        ctx=ctx,
                        generator=generator,
                        allowed_funcs=allowed_funcs,
                        run=run,
                    )
                    _decorate_and_check(outcome, objective, constraints)
                except TrialFailure as exc:
                    outcome = self._failure(candidate.trial_id, str(exc), trial_dir)
                except Exception as exc:  # noqa: BLE001 — isolate per-candidate
                    message = f"{type(exc).__name__}: {exc}"
                    logger.error(
                        f"[{candidate.trial_id}] FAILED — {message}",
                        category=LogCategory.COMPILATION,
                    )
                    outcome = self._failure(candidate.trial_id, message, trial_dir)
                run.summary["status"] = outcome.status
                if "objective_score" in outcome.metrics:
                    run.summary["eval/objective_score"] = outcome.metrics[
                        "objective_score"
                    ]
            outcomes.append(outcome)

        total_duration = time.time() - start

        # --- Run-level frontier + summary files -----------------------------
        pareto = pareto_frontier(outcomes)
        _write_trials_summary(ctx.paths.sweep, outcomes)
        _write_pareto_frontier(ctx.paths.sweep, pareto)
        _write_pysr_stats(
            ctx.paths.sweep,
            _pysr_search_stats(defaults, fronts, outcomes, pareto),
        )

        best_trial_id: str | None = None
        if objective is not None:
            succeeded = [o for o in outcomes if o.status == "succeeded"]
            if succeeded:
                best_trial_id = max(
                    succeeded,
                    key=lambda o: o.metrics.get("objective_score", float("-inf")),
                ).trial_id

        succeeded_n = sum(1 for o in outcomes if o.status == "succeeded")
        logger.info(
            f"PySR stage complete: {succeeded_n}/{len(outcomes)} candidates "
            f"succeeded, {len(pareto)} on the Pareto frontier "
            f"(in {total_duration:.1f}s).",
            category=LogCategory.TRAINING,
        )
        return HpoResult(
            backend=self.name,
            optimizer="pysr",
            trials=outcomes,
            best_trial_id=best_trial_id,
            pareto_trial_ids=[o.trial_id for o in pareto],
            total_duration_s=total_duration,
            fit_duration_s=fit_duration,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _failure(trial_id: str, message: str, trial_dir: Path) -> TrialOutcome:
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / "error.txt").write_text(message, encoding="utf-8")
        log().warn(f"[{trial_id}] {message}", category=LogCategory.COMPILATION)
        return TrialOutcome(
            trial_id=trial_id,
            status="error",
            error_message=message,
            extra={"error": message},
        )

    @staticmethod
    def _log_hall_of_fame(fit_run: Any, fronts: list[Any]) -> None:
        """Log the full hall-of-fame (every front member) as a W&B table."""
        import wandb

        table = wandb.Table(
            columns=["output", "complexity", "loss", "score", "equation"]
        )
        for out_idx, front in enumerate(fronts):
            for _, row in front.iterrows():
                table.add_data(
                    out_idx,
                    int(row["complexity"]),
                    float(row["loss"]),
                    float(row["score"]),
                    str(row["equation"]),
                )
        fit_run.log({"pysr/hall_of_fame": table})
