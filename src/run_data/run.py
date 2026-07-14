"""Load all data for a single pipeline run into a :class:`RunData`."""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.objectives import build_objective

from .config import (
    pick_error_value,
    pick_trial_metric,
    read_constraints,
    resolve_run_status,
)
from .models import RunData, TrainingHistory, TrialData
from .wandb_io import (
    fetch_wandb_run_names,
    has_local_training_data,
    load_dataset_stats,
    load_wandb_history,
    read_wandb_run_meta,
)


def _detect_varied_keys(trials: list[TrialData]) -> list[str]:
    """Return hparam keys whose values are not identical across all trials."""
    if len(trials) <= 1:
        return list(trials[0].hparams.keys()) if trials else []

    reference = trials[0].hparams
    return [
        key for key in reference if len({str(t.hparams.get(key)) for t in trials}) > 1
    ]


def load_run(run_dir: str | Path) -> RunData:
    """Load all data for a single pipeline run.

    Args:
        run_dir: Path to the run output directory
                 (e.g. ``output/runs/Xds3zN_diffuse_2026-05-06_132443_a1b2``).

    Returns:
        :class:`RunData` with all trials populated.
    """
    run_dir = Path(run_dir)

    with open(run_dir / "summary.json") as f:
        summary = json.load(f)

    cfg_path = run_dir / "resolved_config.json"
    if not cfg_path.exists():
        cfg_path = run_dir / "config.json"
    with open(cfg_path) as f:
        config = json.load(f)

    dataset_stats = load_dataset_stats(run_dir)

    wandb_dir = run_dir / "wandb"

    # ── Objective config ──────────────────────────────────────────────────
    # New schema: hpo.objective.{mode, formula:{name,k}}.
    # Legacy schema (read-only fallback): optimization.objective.{name,k}.
    hpo_cfg = config.get("hpo") or {}
    objective_cfg = (
        hpo_cfg.get("objective") if isinstance(hpo_cfg, dict) else {}
    ) or {}
    formula_raw = objective_cfg.get("formula") or {}
    if isinstance(formula_raw, dict) and formula_raw:
        objective_name = str(formula_raw.get("name") or "neg_error")
        objective_k = float(formula_raw.get("k") or 50.0)
    elif isinstance(objective_cfg, dict) and objective_cfg.get("mode") == "multi":
        # Multi-objective: no scalar formula. The dashboard treats this as
        # "no per-trial objective score" — handled downstream.
        objective_name = "neg_error"
        objective_k = 50.0
    else:
        # Legacy fallback for resolved_config.json files written by older runs.
        opt_cfg = config.get("optimization", {}) or {}
        legacy_obj = opt_cfg.get("objective") or {}
        if isinstance(legacy_obj, dict):
            objective_name = str(legacy_obj.get("name") or "neg_error")
            objective_k = float(legacy_obj.get("k") or 50.0)
        else:
            objective_name = str(legacy_obj) if legacy_obj else "neg_error"
            objective_k = 50.0

    # ── Per-trial data ────────────────────────────────────────────────────
    trials: list[TrialData] = []
    for ts in summary.get("sweep", {}).get("trials", []):
        trial_id = ts["trial_id"]
        dir_name = trial_id if trial_id.startswith("trial_") else f"trial_{trial_id}"
        trial_dir = run_dir / "sweep" / "trials" / dir_name

        # MLP/LUT trials write hparams.json; PySR trials write candidate.json
        # (one Pareto expression per trial). Flatten whichever is present into
        # the hparams dict so the trial table has useful per-trial columns.
        hparams_path = trial_dir / "hparams.json"
        candidate_path = trial_dir / "candidate.json"
        if hparams_path.exists():
            with open(hparams_path) as f:
                hparams = json.load(f)
        elif candidate_path.exists():
            with open(candidate_path) as f:
                cand = json.load(f)
            equations = [o.get("equation", "") for o in cand.get("outputs", [])]
            hparams = {
                "complexity": cand.get("total_complexity"),
                "data_loss": cand.get("total_loss"),
                "equation": " | ".join(equations),
            }
        else:
            hparams = {}

        correctness_history: list[dict] = []
        performance_history: list[dict] = []
        error_std = error_min = error_max = None
        metric_name: str | None = None

        eval_path = trial_dir / "eval_report.json"
        if eval_path.exists():
            with open(eval_path) as f:
                report = json.load(f)
            correctness_history = report.get("correctness_history", [])
            performance_history = report.get("performance_history", [])
            error_std = pick_error_value(report, "std")
            error_min = pick_error_value(report, "min")
            error_max = pick_error_value(report, "max")
            metric_name = report.get("metric_name")

        # Loss history is parsed lazily (see ``ensure_training_history``) — it
        # is the slowest part of loading a run and is only needed when the
        # Training tab is opened.
        training_history: TrainingHistory | None = None

        def _pick_image(stem: str) -> Path:
            exr = trial_dir / f"{stem}.exr"
            return exr if exr.exists() else trial_dir / f"{stem}.png"

        ref_img = _pick_image("reference")
        inf_img = _pick_image("inference")
        error_map_exr = trial_dir / "error_map.exr"
        error_map_path: Path | None = error_map_exr if error_map_exr.exists() else None

        trial_error = pick_trial_metric(ts, "error")
        trial_speedup = pick_trial_metric(ts, "speedup")

        # Read stored objective_score; compute from metrics when absent (old runs).
        obj_score: float | None = pick_trial_metric(ts, "objective_score")
        if obj_score is None and trial_error is not None and trial_speedup is not None:
            try:
                obj_score = build_objective(
                    objective_name, {"k": objective_k}
                ).evaluate(float(trial_error), float(trial_speedup))
            except Exception:
                obj_score = None

        trials.append(
            TrialData(
                trial_id=trial_id,
                status=ts.get("status", "unknown"),
                hparams=hparams,
                error_mean=trial_error,
                error_std=error_std,
                error_min=error_min,
                error_max=error_max,
                metric_name=metric_name,
                speedup_ratio=trial_speedup,
                objective_score=obj_score,
                correctness_history=correctness_history,
                performance_history=performance_history,
                training_history=training_history,
                wandb_run_name=None,  # filled in below
                reference_image_path=ref_img if ref_img.exists() else None,
                inference_image_path=inf_img if inf_img.exists() else None,
                error_map_path=error_map_path,
                trial_dir=trial_dir,
            )
        )

    # ── Sweep / W&B metadata ─────────────────────────────────────────────
    sweep_id: str | None = None
    sweep_id_file = run_dir / "sweep" / "sweep_id.txt"
    if sweep_id_file.exists():
        sweep_id = sweep_id_file.read_text().strip() or None

    wandb_entity: str | None = None
    wandb_project: str | None = None
    if wandb_dir.exists() and trials:
        meta = read_wandb_run_meta(wandb_dir, trials[0].trial_id)
        wandb_entity = meta.get("entity")
        wandb_project = meta.get("project")

    optimizer = summary.get("optimizer") or summary.get("sweep", {}).get("optimizer")

    # Only resolve W&B run names from a real W&B sweep id. Ax-driven runs use
    # a synthesised "ax-<run-id>" token in sweep_id_file; the W&B API would
    # return 404 for it, so skip the lookup.
    is_real_wandb_sweep = bool(
        sweep_id and not sweep_id.startswith("ax-") and optimizer != "ax"
    )
    if wandb_entity and wandb_project and sweep_id and is_real_wandb_sweep:
        run_names = fetch_wandb_run_names(wandb_entity, wandb_project, sweep_id)
        for trial in trials:
            trial.wandb_run_name = run_names.get(trial.trial_id)

    # Recompute best_trial_id from objective scores (all objectives are maximised).
    scored = [
        t for t in trials if t.objective_score is not None and t.status == "succeeded"
    ]
    if scored:
        best_trial_id: str | None = max(
            scored,
            key=lambda t: t.objective_score,  # type: ignore[arg-type]
        ).trial_id
    else:
        best_trial_id = summary.get("sweep", {}).get("best_trial_id")

    _constraints = read_constraints(hpo_cfg)

    # PySR-only run statistics (absent for other backends and older PySR runs).
    pysr_stats: dict | None = None
    pysr_stats_path = run_dir / "sweep" / "pysr_stats.json"
    if pysr_stats_path.exists():
        with open(pysr_stats_path) as f:
            pysr_stats = json.load(f)

    return RunData(
        run_id=summary["run_id"],
        run_dir=run_dir,
        shader_id=summary["shader_id"],
        target_function=summary["target_function"],
        backend=summary.get("backend", "mlp"),
        config=config,
        dataset_stats=dataset_stats,
        best_trial_id=best_trial_id,
        trials=trials,
        varied_hparam_keys=_detect_varied_keys(trials),
        sweep_id=sweep_id,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        optimizer=optimizer,
        strategy=hpo_cfg.get("strategy") if isinstance(hpo_cfg, dict) else None,
        objective_mode=objective_cfg.get("mode")
        if isinstance(objective_cfg, dict)
        else None,
        status=resolve_run_status(summary),
        pareto_trial_ids=[
            str(t) for t in (summary.get("sweep", {}).get("pareto_trial_ids") or [])
        ],
        speedup_min=_constraints[0],
        error_max=_constraints[1],
        score_min=_constraints[2],
        name=summary.get("name") or config.get("name"),
        experiment=summary.get("experiment") or config.get("experiment"),
        has_wandb_history=has_local_training_data(wandb_dir),
        pysr_stats=pysr_stats,
    )


def ensure_training_history(run: RunData) -> None:
    """Lazily parse per-trial W&B loss history into ``run.trials``.

    No-op after the first call for a given (cached) ``RunData``. Skipped
    entirely when the run has no local W&B run dirs. This is deliberately
    deferred out of :func:`load_run` because the protobuf scan is the slowest
    part of loading a run and is only needed by the Training-loss plot.
    """
    if run.training_history_loaded:
        return
    wandb_dir = run.run_dir / "wandb"
    if wandb_dir.exists():
        for trial in run.trials:
            if trial.training_history is not None:
                continue
            th = load_wandb_history(wandb_dir, trial.trial_id)
            if th is not None:
                th.loss_metric = trial.hparams.get("loss", "L2Relative")
                trial.training_history = th
    run.training_history_loaded = True
