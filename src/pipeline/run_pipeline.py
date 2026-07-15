"""Top-level pipeline orchestrator.

Sequence (per :func:`_run_single_target`):

1. Load + validate the JSON config.
2. Verify the slangtoy directory, target function, and media files exist.
3. Create ``output/runs/<id>_<ts>_<hex4>/`` and persist input + resolved configs.
4. Build the slangpy device (with run-dir + slangtoy include paths) and
   per-run file logger.
5. Reflect the target function and (optionally) enrich it with transitive
   globals.
6. Generate ``<run>/shaders/<id>_collect.slang`` and ``..._infer.slang`` once.
7. Collect or load the training/validation dataset.
8. Resolve the surrogate backend and run its sweep.
9. Write ``summary.json`` with timings, per-trial outcomes, best result.

When more than one run is dispatched (multi-target list/auto mode, or a
directory of configs), a ``suites/suite_<name>_<ts>/`` folder is created and
contains ``suite_summary.json``, ``suite.log``, and copies of all input
configs.  Individual run folders always live under ``runs/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
import gc
import time
import traceback
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import slangpy as spy

from common.Logger import LogCategory
from shader_parsing.parser import ShaderParser
from shader_parsing.generator import ShaderVariantGenerator
from shader_parsing.types import FLOAT_TYPES, FunctionInfo

from .config import PipelineConfig, dump_config, load_config
from .dataset_stage import DatasetPayload, prepare_dataset
from .errors import PipelineError
from .evaluation_stage import append_reference_drift, measure_reference_performance
from .experiments import (
    ExperimentDef,
    ResolvedRun,
    discover_suite,
    resolve_all,
    resolve_run,
)
from .paths import RunPaths, SuitePaths, build_run_paths, build_suite_paths
from .runtime import (
    build_device,
    close_device,
    live_device_count,
    log,
    parse_log_level,
    setup_logging,
)
from .shader_check import validate_shader_assets
from .hpo import HpoResult
from .surrogate import ModelContext, _bootstrap, get_backend
from .trajectory import build_trajectory

try:
    from sync.orchestrator import RunSyncOrchestrator, SyncError  # noqa: F401
    from sync.shader_orchestrator import ShaderSyncOrchestrator  # noqa: F401

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]
    ShaderSyncOrchestrator = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------


# A run's device is closed in `finally`, but Vulkan only reclaims the slot once
# the last Python reference dies, which lags a run or two behind -- so a healthy
# suite sits at 2-3 live devices. The driver refuses to create more at ~39, so a
# count this far above the steady state means devices are accumulating.
_DEVICE_LEAK_THRESHOLD = 8


@dataclass
class FunctionAnalysis:
    """Per-function suitability record used in the suite summary."""

    name: str
    suitable: bool
    reason: Optional[str] = None  # rejection reason; None when suitable
    fan_in: Optional[int] = None
    fan_out: Optional[int] = None
    run_id: Optional[str] = None  # set after the run completes
    status: Optional[str] = None  # "success" | "failure"; set after run


@dataclass
class RunResult:
    """Outcome of one :func:`_run_single_target` call."""

    config_path: Path
    target_function: str
    exit_code: int
    run_id: Optional[str] = None
    run_dir: Optional[Path] = None
    error: Optional[str] = None


@dataclass
class _PlannedRun:
    config: PipelineConfig  # target_function is a plain string
    config_path: Path
    target_name: str
    shader_config: Any
    shader_dir: Path
    canonical_path: Path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a surrogate model for a Slang shader subroutine.\n"
            "All run-time options are sourced from the JSON config; CLI flags "
            "only control logging and dry-run validation."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help=(
            "Path to a pipeline JSON config file, or a directory of *.json "
            "configs to run sequentially."
        ),
    )
    parser.add_argument(
        "--suite-name",
        default=None,
        help=(
            "Name for the suite folder (default: derived from config path). "
            "Only meaningful when --config is a directory or auto-discovery "
            "produces multiple targets."
        ),
    )
    parser.add_argument(
        "--suite-id",
        default=None,
        help=argparse.SUPPRESS,  # internal: passed by parent to subprocess in multiprocess mode
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["silent", "error", "warn", "info", "debug", "verbose", "trace"],
        help="Console / file log verbosity (default: info).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Force W&B mode='offline' regardless of config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Resolve all target functions and print the runs that would be "
            "started, then exit without creating any output."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output"),
        help="Root directory for run folders (default: output/).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Target discovery
# ---------------------------------------------------------------------------


def _float_only_rejection_reason(info: FunctionInfo) -> str:
    """Return a human-readable explanation of why *info* is not float-only."""
    if info.return_type not in ("void", *FLOAT_TYPES):
        return f"return type '{info.return_type}' is not float-compatible"
    for p in info.params:
        if not p.is_float_compatible:
            return f"parameter '{p.name}' has non-float type '{p.type_name}'"
    return "not float-only"


def _discover_targets(
    device,
    canonical_path: Path,
    config: PipelineConfig,
) -> tuple[list[str], list[FunctionAnalysis]]:
    """Return ``(target_names, function_analyses)`` for *config*.

    **Single-string mode** (``target_function`` is a ``str``)
        Validates the named function; raises :exc:`PipelineError` if missing
        or not float-only. Returns a one-element target list and a matching
        one-element analyses list.

    **List mode** (``target_function`` is a ``list[str]``)
        Validates each name; skips unsuitable entries with a warning. Both
        valid and invalid entries appear in *function_analyses*.

    **Auto mode** (``target_function is None``)
        Enumerates all top-level functions via :class:`ShaderParser`; returns
        only the float-only ones as targets. Every function appears in
        *function_analyses* with its rejection reason when not suitable.
    """
    parser = ShaderParser(device, canonical_path)

    if isinstance(config.target_function, str):
        name = config.target_function
        info = parser.get_function_info(name)
        if info is None:
            raise PipelineError(f"Function '{name}' not found in {canonical_path}")
        if not info.is_float_only:
            raise PipelineError(
                f"Function '{name}' is not float-only: "
                f"{_float_only_rejection_reason(info)}"
            )
        return [name], [
            FunctionAnalysis(
                name=name,
                suitable=True,
                fan_in=info.total_input_floats,
                fan_out=info.total_output_floats,
            )
        ]

    if isinstance(config.target_function, list):
        targets: list[str] = []
        analyses: list[FunctionAnalysis] = []
        for name in config.target_function:
            info = parser.get_function_info(name)
            if info is None:
                analyses.append(
                    FunctionAnalysis(
                        name=name,
                        suitable=False,
                        reason="function not found in shader",
                    )
                )
                print(f"  WARNING: '{name}' not found — skipping", file=sys.stderr)
            elif not info.is_float_only:
                reason = _float_only_rejection_reason(info)
                analyses.append(
                    FunctionAnalysis(
                        name=name,
                        suitable=False,
                        reason=reason,
                        fan_in=info.total_input_floats,
                        fan_out=info.total_output_floats,
                    )
                )
                print(f"  WARNING: '{name}' skipped — {reason}", file=sys.stderr)
            else:
                targets.append(name)
                analyses.append(
                    FunctionAnalysis(
                        name=name,
                        suitable=True,
                        fan_in=info.total_input_floats,
                        fan_out=info.total_output_floats,
                    )
                )
        return targets, analyses

    # Auto mode: enumerate all top-level functions
    all_funcs = parser.list_functions()
    targets = []
    analyses = []
    for info in all_funcs:
        if info.is_float_only:
            targets.append(info.name)
            analyses.append(
                FunctionAnalysis(
                    name=info.name,
                    suitable=True,
                    fan_in=info.total_input_floats,
                    fan_out=info.total_output_floats,
                )
            )
        else:
            analyses.append(
                FunctionAnalysis(
                    name=info.name,
                    suitable=False,
                    reason=_float_only_rejection_reason(info),
                )
            )
    return targets, analyses


# ---------------------------------------------------------------------------
# Per-run helpers
# ---------------------------------------------------------------------------


def _resolve_target(
    *,
    device,
    canonical_path: Path,
    config: PipelineConfig,
) -> FunctionInfo:
    assert isinstance(config.target_function, str)
    parser = ShaderParser(device, canonical_path)
    target = parser.get_function_info(config.target_function)
    if target is None:
        raise PipelineError(
            f"Function '{config.target_function}' not found in {canonical_path}"
        )
    if not target.is_float_only:
        raise PipelineError(
            f"Function '{config.target_function}' is not float-only and "
            "cannot be used as a surrogate target."
        )
    if config.transitive_globals:
        call_graph = parser.analyze_transitive_dependencies(config.target_function)
        if call_graph is not None:
            target = call_graph.enrich_target()
    return target


def _generate_variants(
    *,
    paths: RunPaths,
    canonical_path: Path,
    target: FunctionInfo,
    shader_id: str,
) -> tuple[Path, Path]:
    logger = log()
    generator = ShaderVariantGenerator()
    collect_path = paths.shaders / f"{shader_id}_collect.slang"
    infer_path = paths.shaders / f"{shader_id}_infer.slang"
    generator.generate_data_collection(canonical_path, target, collect_path)
    generator.generate_inference(canonical_path, target, infer_path)
    logger.info(
        f"Generated shader variants:\n  collect: {collect_path}\n  infer:   {infer_path}",
        category=LogCategory.COMPILATION,
    )
    return collect_path, infer_path


def _run_status(result: HpoResult | None, error: str | None) -> str:
    """Run-level status: ``succeeded`` | ``constraint_violated`` | ``error``.

    Mirrors the trial vocabulary one level up. A run succeeds if any trial is
    feasible; it is ``constraint_violated`` if trials evaluated but none were
    feasible; and ``error`` if all trials errored or the run failed before
    trials began (dataset/shadertoy load, etc. — ``error`` field set).
    """
    if result is None or not result.trials:
        return "error"
    statuses = {t.status for t in result.trials}
    if "succeeded" in statuses:
        return "succeeded"
    if "constraint_violated" in statuses:
        return "constraint_violated"
    return "error"


def _write_summary(
    *,
    paths: RunPaths,
    config: PipelineConfig,
    dataset: DatasetPayload | None,
    result: HpoResult | None,
    error: str | None,
    total_duration_s: float,
    suite_id: str | None = None,
) -> None:
    summary: dict[str, Any] = {
        "run_id": paths.run_id,
        "name": config.name,
        "experiment": config.experiment,
        "shader_id": config.shader_id,
        "target_function": config.target_function,
        "backend": config.model.type,
        "optimizer": config.hpo.optimizer,
        "total_duration_s": total_duration_s,
        "status": _run_status(result, error),
        "error": error,
        "suite_id": suite_id,
    }
    if dataset is not None:
        summary["dataset"] = {
            "fan_in": dataset.fan_in,
            "fan_out": dataset.fan_out,
            "train_samples": int(dataset.train_array.shape[0]),
            "validation_samples": int(dataset.validation_array.shape[0]),
            "collected_fresh": dataset.collected_fresh,
            "collection_duration_s": dataset.collection_duration_s,
            "npz_path": str(dataset.npz_path),
        }
    if result is not None:
        by_id = {t.trial_id: t for t in result.trials}
        summary["sweep"] = {
            "duration_s": result.total_duration_s,
            "fit_duration_s": result.fit_duration_s,
            "trial_generation_duration_s": result.trial_generation_duration_s,
            "trial_proposal_duration_s": result.trial_proposal_duration_s,
            "trial_report_duration_s": result.trial_report_duration_s,
            "optimizer": result.optimizer,
            "num_trials": len(result.trials),
            "num_succeeded": sum(1 for t in result.trials if t.status == "succeeded"),
            "num_constraint_violated": sum(
                1 for t in result.trials if t.status == "constraint_violated"
            ),
            "num_error": sum(1 for t in result.trials if t.status == "error"),
            "best_trial_id": result.best_trial_id,
            "pareto_trial_ids": result.pareto_trial_ids,
            "pareto": [
                {"trial_id": tid, "metrics": by_id[tid].metrics}
                for tid in result.pareto_trial_ids
                if tid in by_id
            ],
            "trials": [asdict(t) for t in result.trials],
        }
    paths.summary.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _persist_evaluation_trajectory(
    *, run_root: Path, uniforms: list[dict[str, Any]]
) -> None:
    """Persist fully-resolved trajectory samples for exact replay."""
    (run_root / "trajectory.json").write_text(
        json.dumps({"uniforms": uniforms}, indent=2),
        encoding="utf-8",
    )


def _apply_cli_overrides(config: PipelineConfig, args: argparse.Namespace) -> None:
    if args.no_wandb:
        config.logging.wandb.mode = "offline"


# ---------------------------------------------------------------------------
# Single-target runner
# ---------------------------------------------------------------------------


def _run_single_target(
    *,
    config: PipelineConfig,
    config_path: Path,
    log_level: int,
    args: argparse.Namespace,
    shader_config: Any,
    shader_dir: Path,
    canonical_path: Path,
    suite_id: str | None = None,
    orchestrator: Any = None,  # RunSyncOrchestrator | None
) -> RunResult:
    """Run all pipeline phases for one resolved (string) target.

    Re-raises :exc:`KeyboardInterrupt` after writing the per-run summary so
    the suite loop can stop cleanly.
    """
    assert isinstance(config.target_function, str), (
        "target_function must be a string when calling _run_single_target"
    )

    # Phase 2: create run dir + per-run file logger.
    paths = build_run_paths(args.output_root, config.shader_id, config.target_function)
    paths.ensure()
    shutil.copyfile(config_path, paths.config_copy)
    dump_config(config, paths.resolved_config)
    setup_logging(log_level, paths.log_file)

    logger = log()
    logger.info(f"Run id : {paths.run_id}", category=LogCategory.SYSTEM)
    logger.info(f"Run dir: {paths.root.resolve()}", category=LogCategory.SYSTEM)
    logger.info(f"Target : {config.target_function}", category=LogCategory.SYSTEM)
    if suite_id:
        logger.info(f"Suite  : {suite_id}", category=LogCategory.SYSTEM)

    pipeline_start = time.time()
    device: spy.Device | None = None
    dataset_payload: DatasetPayload | None = None
    surrogate_result: HpoResult | None = None
    error: str | None = None
    exit_code = 0
    interrupted = False

    try:
        # Phase 3: device with all include paths.
        lut_shaders_dir = Path(__file__).parent.parent / "lut" / "shaders"
        device = build_device(
            include_paths=[shader_dir, paths.shaders, lut_shaders_dir]
        )

        live = live_device_count()
        logger.info(f"Live slangpy devices: {live}", category=LogCategory.SYSTEM)
        if live >= _DEVICE_LEAK_THRESHOLD:
            logger.warn(
                f"{live} devices alive at run start — devices are accumulating; "
                "a suite will exhaust the driver if this keeps climbing",
                category=LogCategory.SYSTEM,
            )

        # Phase 4: target reflection.
        target = _resolve_target(
            device=device, canonical_path=canonical_path, config=config
        )
        logger.info(
            f"Target  : {target.name} {target.signature()} "
            f"(fan_in={target.total_input_floats}, fan_out={target.total_output_floats})",
            category=LogCategory.GENERAL,
        )

        # Phase 5: generate shader variants once.
        collect_path, infer_path = _generate_variants(
            paths=paths,
            canonical_path=canonical_path,
            target=target,
            shader_id=config.shader_id,
        )

        # Phase 6: evaluation trajectory.
        evaluation_trajectory = build_trajectory(
            config.evaluation.trajectory,
            resolution=(float(config.render.width), float(config.render.height), 1.0),
        )
        _persist_evaluation_trajectory(
            run_root=paths.root,
            uniforms=evaluation_trajectory.uniforms,
        )
        logger.info(
            f"Evaluation trajectory: {len(evaluation_trajectory)} samples "
            f"(type='{config.evaluation.trajectory.type}', "
            f"t={config.evaluation.trajectory.time_interval})",
            category=LogCategory.EVALUATION,
        )

        # Phase 7: dataset.
        dataset_payload = prepare_dataset(
            device=device,
            pipeline_config=config,
            paths=paths,
            shader_config=shader_config,
            collection_shader_path=collect_path,
            target=target,
        )

        # Phase 7.5: shared reference timing — measured once, right before the
        # sweep (GPU state closest to trial conditions), and reused by every
        # trial as its speedup denominator.
        reference_performance = measure_reference_performance(
            device=device,
            shader_config=shader_config,
            canonical_shader_path=canonical_path,
            render=config.render,
            eval_config=config.evaluation,
            trajectory=evaluation_trajectory,
            output_path=paths.reference_eval_report,
        )

        # Phase 8: surrogate optimisation.
        _bootstrap()
        backend = get_backend(config.model.type)
        ctx = ModelContext(
            config=config,
            paths=paths,
            device=device,
            shader_config=shader_config,
            shader_dir=shader_dir,
            canonical_shader_path=canonical_path,
            inference_shader_path=infer_path,
            target_info=target,
            dataset_payload=dataset_payload,
            evaluation_trajectory=evaluation_trajectory,
            reference_performance=reference_performance,
        )
        surrogate_result = backend.optimize(ctx)

        # Optional drift check: re-measure the reference after all trials and
        # report how much its timing moved. Diagnostic only — trial speedups
        # keep the initial measurement.
        if config.evaluation.reference.remeasure_after_sweep:
            post_reference = measure_reference_performance(
                device=device,
                shader_config=shader_config,
                canonical_shader_path=canonical_path,
                render=config.render,
                eval_config=config.evaluation,
                trajectory=evaluation_trajectory,
                output_path=paths.reference_eval_report_post,
            )
            append_reference_drift(
                initial=reference_performance,
                post=post_reference,
                report_path=paths.reference_eval_report_post,
            )

    except KeyboardInterrupt:
        error = "interrupted by user (KeyboardInterrupt)"
        logger.warn(error, category=LogCategory.SYSTEM)
        exit_code = 130
        interrupted = True
    except PipelineError as exc:
        error = f"PipelineError: {exc}"
        logger.error(error, category=LogCategory.SYSTEM)
        exit_code = 2
    except Exception as exc:  # noqa: BLE001 — log everything, never lose stack
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        logger.error(error, category=LogCategory.SYSTEM)
        exit_code = 1
    finally:
        # Vulkan caps concurrent devices and GC does not reclaim them, so a
        # suite of many targets exhausts the driver unless each run closes its
        # own. Everything below this point is CPU/disk only.
        close_device(device)

    duration = time.time() - pipeline_start
    _write_summary(
        paths=paths,
        config=config,
        dataset=dataset_payload,
        result=surrogate_result,
        error=error,
        total_duration_s=duration,
        suite_id=suite_id,
    )
    logger.info(
        f"Pipeline finished in {duration:.1f}s. Summary: {paths.summary}",
        category=LogCategory.SYSTEM,
    )

    # Upload run to B2 if sync is enabled.
    if orchestrator is not None and config.sync.enabled:
        max_lut_bytes = int(config.sync.max_lut_upload_mb * 1024**2)
        skipped_luts = orchestrator.upload_run_async(
            paths.root,
            include_dataset=config.sync.upload_dataset,
            max_lut_bytes=max_lut_bytes,
        )
        logger.info("B2 upload queued in background.", category=LogCategory.SYSTEM)
        if skipped_luts:
            logger.info(
                f"Skipped {len(skipped_luts)} lut.npz file(s) exceeding "
                f"{config.sync.max_lut_upload_mb:g} MB upload cap: "
                f"{', '.join(skipped_luts)}",
                category=LogCategory.SYSTEM,
            )

    result = RunResult(
        config_path=config_path,
        target_function=config.target_function,
        exit_code=exit_code,
        run_id=paths.run_id,
        run_dir=paths.root,
        error=error,
    )

    if interrupted:
        raise KeyboardInterrupt

    return result


# ---------------------------------------------------------------------------
# Suite status file (lightweight progress tracker)
# ---------------------------------------------------------------------------


@dataclass
class _PlannedSubprocessRun:
    """One entry tracked by suite_status.json."""

    source_rel: str  # source config path relative to the suite folder
    resolved_path: Path  # merged config actually handed to the subprocess
    name: str | None
    experiment: str | None
    status: str = "queued"  # queued | running | completed | failed
    run_id: str | None = None
    exit_code: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _write_suite_status(
    suite_paths: SuitePaths,
    planned: list[_PlannedSubprocessRun],
    *,
    started_at: str,
    experiments: dict[str, ExperimentDef] | None = None,
) -> None:
    counts = {"planned": len(planned)}
    for state in ("queued", "running", "completed", "failed"):
        counts[state] = sum(1 for p in planned if p.status == state)

    payload: dict[str, Any] = {
        "suite_id": suite_paths.suite_id,
        "name": suite_paths.name,
        "started_at": started_at,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "counts": counts,
        "runs": [
            {
                "config": p.source_rel,
                "name": p.name,
                "experiment": p.experiment,
                "status": p.status,
                "run_id": p.run_id,
                "exit_code": p.exit_code,
                "started_at": p.started_at,
                "finished_at": p.finished_at,
                "error": p.error,
            }
            for p in planned
        ],
    }
    if experiments:
        run_counts: dict[str, int] = {}
        for p in planned:
            if p.experiment:
                run_counts[p.experiment] = run_counts.get(p.experiment, 0) + 1
        payload["experiments"] = {
            key: {
                "name": exp.name,
                "description": exp.description,
                "source": exp.path.name,
                "run_count": run_counts.get(key, 0),
            }
            for key, exp in experiments.items()
        }

    _atomic_write_json(suite_paths.status_file, payload)


def _snapshot_run_dirs(runs_dir: Path) -> set[str]:
    if not runs_dir.exists():
        return set()
    return {d.name for d in runs_dir.iterdir() if d.is_dir()}


# ---------------------------------------------------------------------------
# Suite summary writers
# ---------------------------------------------------------------------------


def _write_suite_summary(
    *,
    suite_paths: SuitePaths,
    plans: list[_PlannedRun],
    run_results: list[RunResult],
    config_analyses: dict[Path, list[FunctionAnalysis]],
    config_errors: dict[Path, str],
    config_modes: dict[Path, str],
    duration_s: float,
    started_at: str,
) -> None:
    succeeded = sum(1 for r in run_results if r.exit_code == 0)
    failed = len(run_results) - succeeded

    unique_config_names: list[str] = list(
        dict.fromkeys(p.config_path.name for p in plans)
    )

    run_ids = [r.run_id for r in run_results if r.run_id]

    summary: dict[str, Any] = {
        "suite_id": suite_paths.suite_id,
        "name": suite_paths.name,
        "started_at": started_at,
        "duration_s": round(duration_s, 2),
        "input_configs": unique_config_names,
        "total_planned_runs": len(plans),
        "total_executed": len(run_results),
        "total_succeeded": succeeded,
        "total_failed": failed,
        "run_ids": run_ids,
        "runs": [
            {
                "config": r.config_path.name,
                "target_function": r.target_function,
                "run_id": r.run_id,
                "status": "success" if r.exit_code == 0 else "failure",
                "exit_code": r.exit_code,
                "error": r.error,
            }
            for r in run_results
        ],
    }

    if config_errors:
        summary["config_errors"] = [
            {"config": k.name, "error": v} for k, v in config_errors.items()
        ]

    analyses_to_show = {
        cp: analyses
        for cp, analyses in config_analyses.items()
        if config_modes.get(cp) in ("list", "auto")
    }
    if analyses_to_show:
        summary["function_analyses"] = {
            cp.name: {
                "mode": config_modes.get(cp, "unknown"),
                "functions": [asdict(a) for a in analyses],
            }
            for cp, analyses in analyses_to_show.items()
        }

    suite_paths.summary.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    log_lines = [
        f"Suite  : {suite_paths.suite_id}",
        f"Name   : {suite_paths.name}",
        f"Started: {started_at}",
        f"Runs   : {len(run_results)} executed, {succeeded} succeeded, {failed} failed",
        "",
    ]
    for r in run_results:
        status = "OK" if r.exit_code == 0 else f"FAILED ({r.exit_code})"
        log_lines.append(
            f"  [{status:12}] {r.config_path.name} -> {r.target_function}"
            f"  run_id={r.run_id or 'n/a'}"
        )
        if r.error:
            first_line = r.error.splitlines()[0][:120]
            log_lines.append(f"               error: {first_line}")
    log_lines.append(f"\nDuration: {duration_s:.1f}s")
    suite_paths.log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


def _write_suite_summary_from_runs(
    *,
    suite_paths: SuitePaths,
    config_paths: list[Path],
    output_root: Path,
    duration_s: float,
    started_at: str,
    experiments: dict[str, ExperimentDef] | None = None,
) -> None:
    """Aggregate suite summary by scanning output_root/runs/ for matching suite_id."""
    suite_id = suite_paths.suite_id
    runs_dir = output_root / "runs"

    shader_to_config: dict[str, str] = {}
    for config_path in config_paths:
        try:
            config = load_config(config_path)
            shader_to_config[config.shader_id] = config_path.name
        except Exception:
            pass

    run_summaries: list[dict[str, Any]] = []
    total_succeeded = 0
    total_failed = 0

    if runs_dir.exists():
        for run_root in sorted(runs_dir.iterdir()):
            if not run_root.is_dir():
                continue
            summary_file = run_root / "summary.json"
            if not summary_file.exists():
                continue
            try:
                run_data = json.loads(summary_file.read_text(encoding="utf-8"))
                if run_data.get("suite_id") != suite_id:
                    continue
                shader_id_val = run_data.get("shader_id", "")
                config_name = shader_to_config.get(shader_id_val, "unknown")
                error = run_data.get("error")
                # Prefer the run-level status (succeeded/constraint_violated/error);
                # only a feasible run counts as a suite success. Fall back to the
                # error field for summaries written before run-level status existed.
                run_status = run_data.get("status")
                if run_status is not None:
                    status = "success" if run_status == "succeeded" else "failure"
                else:
                    status = "success" if error is None else "failure"
                run_summaries.append(
                    {
                        "config": config_name,
                        "target_function": run_data.get("target_function"),
                        "run_id": run_data.get("run_id", ""),
                        "status": status,
                        "run_status": run_status,
                        "exit_code": 0 if status == "success" else 1,
                        "error": error,
                    }
                )
                if status == "success":
                    total_succeeded += 1
                else:
                    total_failed += 1
            except Exception as exc:
                try:
                    log().warn(
                        f"Failed to read {summary_file}: {exc}",
                        category=LogCategory.SYSTEM,
                    )
                except Exception:
                    pass

    run_ids = [r["run_id"] for r in run_summaries if r["run_id"]]

    suite_summary: dict[str, Any] = {
        "suite_id": suite_id,
        "name": suite_paths.name,
        "started_at": started_at,
        "duration_s": round(duration_s, 2),
        "input_configs": sorted([p.name for p in config_paths]),
        "total_planned_runs": len(run_summaries),
        "total_executed": len(run_summaries),
        "total_succeeded": total_succeeded,
        "total_failed": total_failed,
        "run_ids": run_ids,
        "runs": run_summaries,
    }
    if experiments:
        suite_summary["experiments"] = {
            key: {
                "name": exp.name,
                "description": exp.description,
                "source": exp.path.name,
            }
            for key, exp in experiments.items()
        }

    suite_paths.summary.write_text(
        json.dumps(suite_summary, indent=2, default=str), encoding="utf-8"
    )

    log_lines = [
        f"Suite  : {suite_id}",
        f"Name   : {suite_paths.name}",
        f"Started: {started_at}",
        f"Runs   : {len(run_summaries)} executed, {total_succeeded} succeeded, {total_failed} failed",
        "",
    ]
    for r in run_summaries:
        status = "OK" if r["status"] == "success" else "FAILED"
        log_lines.append(
            f"  [{status:6}] {r['config']:20} -> {r['target_function']:30}"
            f"  run_id={r['run_id'] or 'n/a'}"
        )
        if r["error"]:
            first_line = r["error"].splitlines()[0][:120]
            log_lines.append(f"           error: {first_line}")
    log_lines.append(f"\nDuration: {duration_s:.1f}s")
    suite_paths.log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Multiprocess suite orchestrator
# ---------------------------------------------------------------------------


def _run_suite_multiprocess(
    config_paths: list[Path],
    args: argparse.Namespace,
    orchestrator: Any = None,
    shader_orchestrator: Any = None,
    *,
    suite_paths: SuitePaths | None = None,
    planned: list[_PlannedSubprocessRun] | None = None,
    experiments: dict[str, ExperimentDef] | None = None,
) -> int:
    """Run each config in a separate subprocess for isolated GPU context.

    When ``suite_paths`` is provided the caller has already created the suite
    folder, copied input configs, and built a ``planned`` list (one entry per
    subprocess dispatch).  Otherwise the legacy flow is used: a suite folder
    is created here and ``planned`` is synthesised from ``config_paths``.

    Each subprocess receives ``--config <path>`` pointing at *config_paths[i]*
    (which, for experiment-aware suites, is a pre-merged resolved config).
    """
    log_level = parse_log_level(args.log_level)
    logger = log()
    started_at = datetime.now().isoformat(timespec="seconds")
    suite_start = time.time()

    # Legacy fall-through for single-config invocations without experiments.
    if suite_paths is None and len(config_paths) == 1:
        return _run_suite(config_paths, args, orchestrator, shader_orchestrator)

    if suite_paths is None:
        suite_name = args.suite_name or "batch"
        suite_paths = build_suite_paths(args.output_root, suite_name)
        suite_paths.ensure()
        seen_names: set[str] = set()
        for config_path in config_paths:
            if config_path.name not in seen_names:
                seen_names.add(config_path.name)
                shutil.copyfile(
                    config_path,
                    suite_paths.configs_dir / config_path.name,
                )

    if planned is None:
        planned = [
            _PlannedSubprocessRun(
                source_rel=p.name,
                resolved_path=p,
                name=None,
                experiment=None,
            )
            for p in config_paths
        ]

    print(f"Suite  : {suite_paths.root}")
    _write_suite_status(
        suite_paths, planned, started_at=started_at, experiments=experiments
    )

    runs_dir = args.output_root / "runs"
    exit_codes: list[int] = []
    for i, (config_path, entry) in enumerate(zip(config_paths, planned), 1):
        print(f"\n[{i}/{len(config_paths)}] {entry.source_rel}")

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent.parent.parent / "main.py"),
            "--config",
            str(config_path.resolve()),
            "--log-level",
            args.log_level,
            "--output-root",
            str(args.output_root),
            "--suite-id",
            suite_paths.suite_id,
        ]

        if args.no_wandb:
            cmd.append("--no-wandb")
        if args.dry_run:
            cmd.append("--dry-run")

        logger.debug(
            f"Spawning subprocess: {' '.join(cmd)}", category=LogCategory.SYSTEM
        )

        before = _snapshot_run_dirs(runs_dir)
        entry.status = "running"
        entry.started_at = datetime.now().isoformat(timespec="seconds")
        _write_suite_status(
            suite_paths, planned, started_at=started_at, experiments=experiments
        )

        result = subprocess.run(cmd)
        exit_codes.append(result.returncode)

        new_runs = sorted(_snapshot_run_dirs(runs_dir) - before)
        entry.run_id = new_runs[0] if new_runs else None
        entry.exit_code = result.returncode
        entry.finished_at = datetime.now().isoformat(timespec="seconds")
        entry.status = "completed" if result.returncode == 0 else "failed"
        if result.returncode != 0:
            entry.error = f"subprocess exit code {result.returncode}"
            print(
                f"  -> subprocess exited with code {result.returncode}", file=sys.stderr
            )
        else:
            print(f"  -> OK  run_id={entry.run_id or 'n/a'}")

        _write_suite_status(
            suite_paths, planned, started_at=started_at, experiments=experiments
        )
        _write_suite_summary_from_runs(
            suite_paths=suite_paths,
            config_paths=config_paths,
            output_root=args.output_root,
            duration_s=time.time() - suite_start,
            started_at=started_at,
            experiments=experiments,
        )
        if orchestrator is not None:
            orchestrator.upload_suite_async(suite_paths.root)

        gc.collect()

    _write_suite_summary_from_runs(
        suite_paths=suite_paths,
        config_paths=config_paths,
        output_root=args.output_root,
        duration_s=time.time() - suite_start,
        started_at=started_at,
        experiments=experiments,
    )
    if orchestrator is not None:
        orchestrator.upload_suite_async(suite_paths.root)

    logger.info(
        f"Suite complete. Summary: {suite_paths.summary}", category=LogCategory.SYSTEM
    )
    print(f"\nSuite complete. Summary: {suite_paths.summary}")

    return max(exit_codes) if exit_codes else 0


# ---------------------------------------------------------------------------
# In-process suite orchestrator
# ---------------------------------------------------------------------------


def _run_suite(
    config_paths: list[Path],
    args: argparse.Namespace,
    orchestrator: Any = None,
    shader_orchestrator: Any = None,
) -> int:
    """Resolve targets for all configs then execute one run per target.

    Creates a ``suites/suite_<name>_<ts>/`` folder when more than one run is
    dispatched and no ``--suite-id`` was provided by a parent process.
    """
    log_level = parse_log_level(args.log_level)
    started_at = datetime.now().isoformat(timespec="seconds")
    suite_start = time.time()

    # When --suite-id is set, we're running as a subprocess under _run_suite_multiprocess.
    # Use the provided suite_id; don't create our own suite folder.
    provided_suite_id: str | None = args.suite_id

    # ── Planning phase ───────────────────────────────────────────────────────

    plans: list[_PlannedRun] = []
    config_analyses: dict[Path, list[FunctionAnalysis]] = {}
    config_errors: dict[Path, str] = {}
    config_modes: dict[Path, str] = {}

    for config_path in config_paths:
        try:
            config = load_config(config_path)
            _apply_cli_overrides(config, args)
            if shader_orchestrator is not None:
                try:
                    shader_orchestrator.ensure_shader(config.shader_id)
                except Exception as exc:  # SyncError or anything unexpected
                    print(f"[shader-sync] Warning: {exc}", file=sys.stderr)
            shader_config, shader_dir = validate_shader_assets(config.shader_id)
            canonical_path = shader_config.get_slang_path()
        except PipelineError as exc:
            print(f"ERROR: {config_path.name}: {exc}", file=sys.stderr)
            config_errors[config_path] = str(exc)
            continue

        if config.target_function is None:
            config_modes[config_path] = "auto"
        elif isinstance(config.target_function, list):
            config_modes[config_path] = "list"
        else:
            config_modes[config_path] = "single"

        tmp_device: spy.Device | None = None
        try:
            tmp_device = build_device(include_paths=[shader_dir])
            targets, analyses = _discover_targets(tmp_device, canonical_path, config)
        except PipelineError as exc:
            print(f"ERROR: {config_path.name}: {exc}", file=sys.stderr)
            config_errors[config_path] = str(exc)
            continue
        finally:
            close_device(tmp_device)

        config_analyses[config_path] = analyses

        if not targets:
            msg = "no suitable float-only target functions found"
            print(f"WARNING: {config_path.name}: {msg}", file=sys.stderr)
            config_errors[config_path] = msg
            continue

        for target_name in targets:
            cfg = copy.deepcopy(config)
            cfg.target_function = target_name
            plans.append(
                _PlannedRun(
                    config=cfg,
                    config_path=config_path,
                    target_name=target_name,
                    shader_config=shader_config,
                    shader_dir=shader_dir,
                    canonical_path=canonical_path,
                )
            )

    # ── Dry-run ──────────────────────────────────────────────────────────────
    if args.dry_run:
        total = len(plans)
        print(f"Dry-run: {total} run(s) planned.")
        for i, p in enumerate(plans, 1):
            mode = config_modes.get(p.config_path, "?")
            a = next(
                (
                    x
                    for x in config_analyses.get(p.config_path, [])
                    if x.name == p.target_name
                ),
                None,
            )
            fan = f"  fan_in={a.fan_in}, fan_out={a.fan_out}" if a else ""
            print(
                f"  [{i}/{total}] {p.config_path.name} -> {p.target_name}{fan}  [{mode}]"
            )

        for config_path, analyses in config_analyses.items():
            unsuitable = [a for a in analyses if not a.suitable]
            if unsuitable:
                print(
                    f"\n  Skipped in {config_path.name} "
                    f"({len(unsuitable)} function(s) not suitable):"
                )
                for a in unsuitable:
                    print(f"    - {a.name}: {a.reason}")

        if config_errors:
            print(f"\n  Errors ({len(config_errors)}):")
            for cfg_path, err in config_errors.items():
                print(f"    {cfg_path.name}: {err}")

        if not plans:
            print("No runs would be started.", file=sys.stderr)
            return 2
        return 0

    # ── Suite folder (only when > 1 run and not a subprocess) ────────────────
    suite_paths: SuitePaths | None = None
    suite_id: str | None = provided_suite_id

    if len(plans) > 1 and provided_suite_id is None:
        suite_name = args.suite_name or (
            config_paths[0].parent.name
            if len(config_paths) == 1
            else config_paths[0].stem
        )
        suite_paths = build_suite_paths(args.output_root, suite_name)
        suite_paths.ensure()
        seen_names: set[str] = set()
        for p in plans:
            if p.config_path.name not in seen_names:
                seen_names.add(p.config_path.name)
                shutil.copyfile(
                    p.config_path,
                    suite_paths.configs_dir / p.config_path.name,
                )
        suite_id = suite_paths.suite_id
        print(f"Suite  : {suite_paths.root}")

    # ── Execute runs ──────────────────────────────────────────────────────────
    run_results: list[RunResult] = []
    worst = 2 if config_errors else 0

    for i, plan in enumerate(plans, 1):
        print(f"\n[{i}/{len(plans)}] {plan.config_path.name} -> {plan.target_name}")

        try:
            result = _run_single_target(
                config=plan.config,
                config_path=plan.config_path,
                log_level=log_level,
                args=args,
                shader_config=plan.shader_config,
                shader_dir=plan.shader_dir,
                canonical_path=plan.canonical_path,
                suite_id=suite_id,
                orchestrator=orchestrator,
            )
        except KeyboardInterrupt:
            print("\nInterrupted — stopping suite.", file=sys.stderr)
            if suite_paths is not None:
                _write_suite_summary(
                    suite_paths=suite_paths,
                    plans=plans,
                    run_results=run_results,
                    config_analyses=config_analyses,
                    config_errors=config_errors,
                    config_modes=config_modes,
                    duration_s=time.time() - suite_start,
                    started_at=started_at,
                )
                print(f"Partial suite summary: {suite_paths.summary}", file=sys.stderr)
            return 130

        gc.collect()
        run_results.append(result)

        for a in config_analyses.get(plan.config_path, []):
            if a.name == plan.target_name:
                a.run_id = result.run_id
                a.status = "success" if result.exit_code == 0 else "failure"
                break

        status_str = (
            "OK" if result.exit_code == 0 else f"FAILED (exit {result.exit_code})"
        )
        print(f"  -> {status_str}  run_id={result.run_id or 'n/a'}")
        worst = max(worst, result.exit_code)

        # Incrementally update + upload suite manifest after each run.
        if suite_paths is not None:
            _write_suite_summary(
                suite_paths=suite_paths,
                plans=plans,
                run_results=run_results,
                config_analyses=config_analyses,
                config_errors=config_errors,
                config_modes=config_modes,
                duration_s=time.time() - suite_start,
                started_at=started_at,
            )
            if orchestrator is not None:
                orchestrator.upload_suite_async(suite_paths.root)

    # ── Final suite summary ───────────────────────────────────────────────────
    if suite_paths is not None:
        _write_suite_summary(
            suite_paths=suite_paths,
            plans=plans,
            run_results=run_results,
            config_analyses=config_analyses,
            config_errors=config_errors,
            config_modes=config_modes,
            duration_s=time.time() - suite_start,
            started_at=started_at,
        )
        if orchestrator is not None:
            orchestrator.upload_suite_async(suite_paths.root)
        print(f"\nSuite complete. Summary: {suite_paths.summary}")

    return worst


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_pipeline(argv: list[str] | None = None) -> int:
    """Entry point — returns a process exit code."""
    args = parse_args(argv)

    # Derive suite_name if not provided by the user.
    if not args.suite_name:
        if args.config.is_dir():
            args.suite_name = args.config.name
        else:
            args.suite_name = args.config.stem

    # Create orchestrators from environment (no-op if B2 not configured).
    orchestrator = None
    shader_orchestrator = None
    if _SYNC_AVAILABLE:
        orchestrator = RunSyncOrchestrator.try_create(args.output_root)
        shader_orchestrator = ShaderSyncOrchestrator.try_create(Path(".").resolve())

    if args.config.is_dir():
        try:
            experiments, resolved_runs = resolve_all(args.config)
        except PipelineError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        if not resolved_runs:
            print(
                f"ERROR: no run configs found in {args.config} "
                f"(experiment files alone do not produce runs)",
                file=sys.stderr,
            )
            return 2

        suite_paths = build_suite_paths(args.output_root, args.suite_name)
        suite_paths.ensure()

        # Persist originals + experiment files for traceability.
        for r in resolved_runs:
            rel = r.source_path.relative_to(args.config)
            dest = suite_paths.configs_dir / str(rel).replace("/", "__")
            shutil.copyfile(r.source_path, dest)
        for exp in experiments.values():
            shutil.copyfile(exp.path, suite_paths.configs_dir / exp.path.name)

        # Write resolved (merged) configs and build the planned list.
        resolved_paths: list[Path] = []
        planned: list[_PlannedSubprocessRun] = []
        for r in resolved_runs:
            rel = r.source_path.relative_to(args.config)
            flat_name = str(rel).replace("/", "__")
            resolved_target = suite_paths.resolved_configs_dir / flat_name
            resolved_target.write_text(
                json.dumps(r.merged, indent=2, default=str), encoding="utf-8"
            )
            resolved_paths.append(resolved_target)
            planned.append(
                _PlannedSubprocessRun(
                    source_rel=str(rel),
                    resolved_path=resolved_target,
                    name=r.merged.get("name"),
                    experiment=r.experiment.key if r.experiment else None,
                )
            )

        exit_code = _run_suite_multiprocess(
            resolved_paths,
            args,
            orchestrator,
            shader_orchestrator,
            suite_paths=suite_paths,
            planned=planned,
            experiments=experiments,
        )
    else:
        config_path = args.config
        # Skip experiment resolution when invoked as a subprocess by
        # _run_suite_multiprocess — those configs are already pre-merged and
        # live in a resolved_configs/ folder without the parent experiment file.
        resolved: ResolvedRun | None = None
        if args.suite_id is None:
            try:
                experiments, _ = discover_suite(config_path.parent)
                resolved = resolve_run(config_path, experiments)
            except PipelineError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2

        if resolved is not None and resolved.experiment is not None:
            # Materialise the merged config so _run_single_target's
            # config_copy reflects the fully-resolved input.
            args.output_root.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(
                tempfile.mkdtemp(prefix="resolved_", dir=str(args.output_root))
            )
            config_path = tmp_dir / args.config.name
            config_path.write_text(
                json.dumps(resolved.merged, indent=2, default=str),
                encoding="utf-8",
            )

        exit_code = _run_suite([config_path], args, orchestrator, shader_orchestrator)

    if orchestrator is not None:
        print("[sync] Waiting for uploads to finish…")
        orchestrator.wait_for_uploads()

    return exit_code
