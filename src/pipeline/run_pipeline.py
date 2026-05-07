"""Top-level pipeline orchestrator.

Sequence (per :func:`run_pipeline`):

1. Load + validate the JSON config.
2. Verify the slangtoy directory, target function, and media files exist.
3. Create ``output/<id>_<ts>/`` and persist input + resolved configs.
4. Build the slangpy device (with run-dir + slangtoy include paths) and
   per-run file logger.
5. Reflect the target function and (optionally) enrich it with transitive
   globals.
6. Generate ``<run>/shaders/<id>_collect.slang`` and ``..._infer.slang`` once.
7. Collect or load the training/validation dataset.
8. Resolve the surrogate backend and run its sweep.
9. Write ``summary.json`` with timings, per-trial outcomes, best result.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.Logger import LogCategory
from shader_parsing.parser import ShaderParser
from shader_parsing.generator import ShaderVariantGenerator
from shader_parsing.types import FunctionInfo

from .config import PipelineConfig, dump_config, load_config
from .dataset_stage import DatasetPayload, prepare_dataset
from .errors import PipelineError
from .paths import RunPaths, build_run_paths
from .runtime import build_device, log, parse_log_level, setup_logging
from .shader_check import validate_shader_assets
from .surrogate import SurrogateContext, SurrogateResult, _bootstrap, get_backend
from .trajectory import build_trajectory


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
        help="Path to a pipeline JSON config file, or a directory of *.json configs to run sequentially.",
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
        help="Validate config + assets, then exit before creating any output.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output"),
        help="Root directory for run folders (default: output/).",
    )
    return parser.parse_args(argv)


def _resolve_target(
    *,
    device,
    canonical_path: Path,
    config: PipelineConfig,
) -> FunctionInfo:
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


def _write_summary(
    *,
    paths: RunPaths,
    config: PipelineConfig,
    dataset: DatasetPayload | None,
    result: SurrogateResult | None,
    error: str | None,
    total_duration_s: float,
) -> None:
    summary: dict[str, Any] = {
        "run_id": paths.run_id,
        "shader_id": config.shader_id,
        "target_function": config.target_function,
        "backend": config.optimization.backend,
        "total_duration_s": total_duration_s,
        "error": error,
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
        summary["sweep"] = {
            "duration_s": result.total_duration_s,
            "num_trials": len(result.trials),
            "num_succeeded": sum(1 for t in result.trials if t.status == "succeeded"),
            "best_trial_id": result.best_trial_id,
            "trials": [asdict(t) for t in result.trials],
        }
    paths.summary.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _apply_cli_overrides(config: PipelineConfig, args: argparse.Namespace) -> None:
    if args.no_wandb:
        config.optimization.wandb.mode = "offline"


def _run_single(config_path: Path, args: argparse.Namespace) -> int:
    """Run the pipeline for one config file. Returns a process exit code."""
    log_level = parse_log_level(args.log_level)

    # Phase 1: load config + verify assets exist on disk (no device, no run dir).
    try:
        config = load_config(config_path)
        _apply_cli_overrides(config, args)
        shader_config, shader_dir = validate_shader_assets(config.shader_id)
        canonical_path = shader_config.get_slang_path()
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Dry-run: also validate the target function via a transient device,
    # then exit before any output is created.
    if args.dry_run:
        try:
            tmp_device = build_device(include_paths=[shader_dir])
            target = _resolve_target(
                device=tmp_device, canonical_path=canonical_path, config=config
            )
        except PipelineError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print("Dry-run OK.")
        print(f"  shader     : {canonical_path}")
        print(f"  target     : {target.name} {target.signature()}")
        print(
            f"  fan_in/out : {target.total_input_floats} / {target.total_output_floats}"
        )
        return 0

    # Phase 2: create run dir + per-run file logger.
    paths = build_run_paths(args.output_root, config.shader_id)
    paths.ensure()
    shutil.copyfile(config_path, paths.config_copy)
    dump_config(config, paths.resolved_config)
    setup_logging(log_level, paths.log_file)

    logger = log()
    logger.info(f"Run id: {paths.run_id}", category=LogCategory.SYSTEM)
    logger.info(f"Run dir: {paths.root.resolve()}", category=LogCategory.SYSTEM)

    pipeline_start = time.time()
    dataset_payload: DatasetPayload | None = None
    surrogate_result: SurrogateResult | None = None
    error: str | None = None
    exit_code = 0

    try:
        # Phase 3: device with both include paths.
        device = build_device(include_paths=[shader_dir, paths.shaders])

        # Phase 4: target reflection (now backed by the real device).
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

        # Phase 6: evaluation trajectory (shared across all surrogate trials).
        evaluation_trajectory = build_trajectory(
            config.evaluation.trajectory,
            resolution=(float(config.render.width), float(config.render.height), 1.0),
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

        # Phase 8: surrogate optimisation.
        _bootstrap()
        backend = get_backend(config.optimization.backend)
        ctx = SurrogateContext(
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
        )
        surrogate_result = backend.optimize(ctx)

    except KeyboardInterrupt:
        error = "interrupted by user (KeyboardInterrupt)"
        logger.warn(error, category=LogCategory.SYSTEM)
        exit_code = 130
    except PipelineError as exc:
        error = f"PipelineError: {exc}"
        logger.error(error, category=LogCategory.SYSTEM)
        exit_code = 2
    except Exception as exc:  # noqa: BLE001 — log everything, never lose stack
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        logger.error(error, category=LogCategory.SYSTEM)
        exit_code = 1

    duration = time.time() - pipeline_start
    _write_summary(
        paths=paths,
        config=config,
        dataset=dataset_payload,
        result=surrogate_result,
        error=error,
        total_duration_s=duration,
    )
    logger.info(
        f"Pipeline finished in {duration:.1f}s. Summary: {paths.summary}",
        category=LogCategory.SYSTEM,
    )
    return exit_code


def run_pipeline(argv: list[str] | None = None) -> int:
    """Entry point — returns a process exit code."""
    args = parse_args(argv)

    if args.config.is_dir():
        configs = sorted(args.config.glob("*.json"))
        if not configs:
            print(f"ERROR: no *.json files found in {args.config}", file=sys.stderr)
            return 2
        worst = 0
        for i, cfg in enumerate(configs, 1):
            print(f"\n[{i}/{len(configs)}] Config: {cfg}")
            try:
                code = _run_single(cfg, args)
            except KeyboardInterrupt:
                print("\nInterrupted — stopping batch.", file=sys.stderr)
                return 130
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR (unhandled): {exc}", file=sys.stderr)
                code = 1
            if code == 130:
                return 130
            if code != 0:
                print(f"  {cfg.name} failed with exit code {code}.", file=sys.stderr)
            worst = max(worst, code)
        return worst

    return _run_single(args.config, args)
