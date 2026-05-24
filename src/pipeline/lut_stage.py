"""LUT surrogate backend.

Fills a multi-dimensional lookup table on the GPU by evaluating the target
function on a regular grid (one cell per thread, dispatched in batches via
a uniform offset), uploads the resulting buffer as a ``BufferLUT`` /
``LerpBufferLUT``, and evaluates it against the canonical shader.

Like the MLP backend, W&B is used to log each trial. No training loop runs;
a "trial" is one combination of (resolution, sampling, filling_strategy).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy
import wandb
from slangpy.experimental.gridarg import grid

from adapter.BufferLUTAttachment import BufferLUTAttachment
from common.Logger import LogCategory
from lut_buffer import (
    FillableBufferLUT,
    LUTGeometry,
    Mapping,
    SHADER_DIR as LUT_SHADER_DIR,
    size_bytes,
)
from renderer.Renderer import FragmentRenderer
from shader_parsing.generator import ShaderVariantGenerator

from .config import LUTDefaults, PipelineConfig
from .objectives import build_objective, sweep_metric_for_objective
from .dataset_stage import DatasetPayload
from .errors import TrialFailure
from .evaluation_stage import run_evaluation
from .runtime import log
from .surrogate import SurrogateContext, SurrogateResult, TrialOutcome


# ---------------------------------------------------------------------------
# Per-trial config
# ---------------------------------------------------------------------------


@dataclass
class _LUTHParams:
    resolution: list[int] | int
    sampling: str
    filling_strategy: str
    domain: list[tuple[float, float]] | None

    @classmethod
    def merge(cls, defaults: LUTDefaults, sweep: dict[str, Any]) -> "_LUTHParams":
        raw_res = sweep.get("resolution", defaults.resolution)
        if isinstance(raw_res, (list, tuple)):
            resolution: list[int] | int = [int(r) for r in raw_res]
        else:
            resolution = int(raw_res)
        return cls(
            resolution=resolution,
            sampling=str(sweep.get("sampling", defaults.sampling)),
            filling_strategy=str(
                sweep.get("filling_strategy", defaults.filling_strategy)
            ),
            domain=defaults.domain,
        )

    def resolve_resolutions(self, input_dim: int) -> list[int]:
        """Broadcast a scalar resolution to a list of length *input_dim*."""
        if isinstance(self.resolution, list):
            if len(self.resolution) != input_dim:
                raise TrialFailure(
                    f"lut_defaults.resolution has {len(self.resolution)} entries "
                    f"but target function has input_dim={input_dim}."
                )
            return self.resolution
        return [self.resolution] * input_dim


# ---------------------------------------------------------------------------
# Batched GPU fill
# ---------------------------------------------------------------------------


def _dispatch_batched_fill(
    device: spy.Device,
    fill_fn,
    lut: FillableBufferLUT,
    mapping: Mapping,
    *,
    n_cells: int,
    batch_size: int,
    logger,
    trial_id: str,
) -> None:
    """Dispatch the auto-generated fill function in batches.

    The shader takes ``(lut, mapping, thread_id, offset)`` where the effective
    cell index is ``thread_id + offset``. Threads with ``idx >= n_cells``
    early-exit, so the final batch may over-dispatch safely.
    """
    batch = max(1, min(int(batch_size), n_cells))
    n_batches = math.ceil(n_cells / batch)
    cmd = device.create_command_encoder()
    for b in range(n_batches):
        offset = b * batch
        fill_fn.append_to(
            cmd,
            lut=lut,
            mapping=mapping,
            thread_id=grid((batch,)),
            offset=offset,
        )
    device.submit_command_buffer(cmd.finish())
    device.wait()
    logger.info(
        f"[trial {trial_id}] LUT fill dispatched in {n_batches} batch(es) "
        f"of up to {batch} cells.",
        category=LogCategory.TRAINING,
    )


# ---------------------------------------------------------------------------
# LUTStage
# ---------------------------------------------------------------------------


class LUTStage:
    """Fill + evaluate a LUT surrogate for one target function."""

    name = "lut"

    def optimize(self, ctx: SurrogateContext) -> SurrogateResult:
        logger = log()
        sweep_cfg = ctx.config.optimization.sweep
        wandb_cfg = ctx.config.optimization.wandb
        ctx.paths.sweep.mkdir(exist_ok=True)
        ctx.paths.trials.mkdir(exist_ok=True)

        # The fill shader only depends on the target function signature, so we
        # generate it once per run. Inference variants are per-trial because
        # sampling mode may be swept.
        generator = ShaderVariantGenerator()
        fill_shader_path = ctx.paths.shaders / f"{ctx.config.shader_id}_lut_fill.slang"
        generator.generate_lut_fill(
            ctx.canonical_shader_path, ctx.target_info, fill_shader_path
        )
        logger.info(
            f"Generated LUT fill shader: {fill_shader_path}",
            category=LogCategory.COMPILATION,
        )

        is_fixed_run = not sweep_cfg.parameters and not sweep_cfg.sweep_id

        outcomes: list[TrialOutcome] = []
        start = time.time()

        if is_fixed_run:
            group = ctx.paths.root.name
            logger.info(
                f"No sweep parameters — running {sweep_cfg.count} fixed LUT trial(s) "
                f"(group={group})",
                category=LogCategory.TRAINING,
            )
            for _ in range(sweep_cfg.count):
                outcome = _run_lut_trial(
                    ctx,
                    fill_shader_path=fill_shader_path,
                    generator=generator,
                    wandb_cfg=wandb_cfg,
                    extra_tags=["fixed-trial"],
                    group=group,
                )
                outcomes.append(outcome)
        else:
            sweep_id = sweep_cfg.sweep_id
            if sweep_id:
                logger.info(
                    f"Attaching to existing W&B sweep {sweep_id}",
                    category=LogCategory.TRAINING,
                )
            else:
                sweep_definition: dict[str, Any] = {
                    "method": sweep_cfg.method,
                    "metric": sweep_metric_for_objective(
                        build_objective(
                            ctx.config.optimization.objective.name,
                            {"k": ctx.config.optimization.objective.k},
                        )
                    ),
                    "parameters": dict(sweep_cfg.parameters),
                }
                if sweep_cfg.early_terminate:
                    sweep_definition["early_terminate"] = dict(
                        sweep_cfg.early_terminate
                    )
                sweep_id = wandb.sweep(
                    sweep_definition,
                    project=wandb_cfg.project,
                    entity=wandb_cfg.entity,
                )
                logger.info(
                    f"Created W&B sweep {sweep_id}", category=LogCategory.TRAINING
                )
            ctx.paths.sweep_id_file.write_text(sweep_id, encoding="utf-8")

            def _trial_entry() -> None:
                outcome = _run_lut_trial(
                    ctx,
                    fill_shader_path=fill_shader_path,
                    generator=generator,
                    wandb_cfg=wandb_cfg,
                )
                outcomes.append(outcome)

            wandb.agent(
                sweep_id,
                function=_trial_entry,
                project=wandb_cfg.project,
                entity=wandb_cfg.entity,
                count=sweep_cfg.count,
            )

        duration = time.time() - start

        succeeded = [o for o in outcomes if o.status == "succeeded"]
        best = (
            max(
                succeeded,
                key=lambda o: (
                    o.objective_score
                    if o.objective_score is not None
                    else float("-inf")
                ),
            )
            if succeeded
            else None
        )
        logger.info(
            f"LUT {'fixed' if is_fixed_run else 'sweep'} complete: "
            f"{len(succeeded)}/{len(outcomes)} trials succeeded in {duration:.1f}s.",
            category=LogCategory.TRAINING,
        )
        return SurrogateResult(
            backend=self.name,
            trials=outcomes,
            best_trial_id=best.trial_id if best else None,
            total_duration_s=duration,
        )


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------


def _derive_domain(
    X: np.ndarray,
    hp: _LUTHParams,
    input_dim: int,
) -> list[tuple[float, float]]:
    """Return per-dimension (lo, hi) domain.

    Uses ``hp.domain`` when set; otherwise computes min/max from *X*.
    A small epsilon guard ensures lo < hi even for constant inputs.
    """
    if hp.domain is not None:
        if len(hp.domain) != input_dim:
            raise TrialFailure(
                f"lut_defaults.domain has {len(hp.domain)} entries "
                f"but target function has input_dim={input_dim}."
            )
        for lo, hi in hp.domain:
            if hi <= lo:
                raise TrialFailure(
                    f"lut_defaults.domain entry [{lo}, {hi}] is invalid (hi <= lo)."
                )
        return list(hp.domain)

    domain: list[tuple[float, float]] = []
    for d in range(input_dim):
        lo = float(X[:, d].min())
        hi = float(X[:, d].max())
        if hi <= lo:
            hi = lo + 1e-3
        domain.append((lo, hi))
    return domain


def _run_lut_trial(
    ctx: SurrogateContext,
    *,
    fill_shader_path: Path,
    generator: ShaderVariantGenerator,
    wandb_cfg,
    extra_tags: list[str] | None = None,
    group: str | None = None,
) -> TrialOutcome:
    logger = log()
    pipeline_cfg: PipelineConfig = ctx.config
    defaults = pipeline_cfg.optimization.lut_defaults
    payload: DatasetPayload = ctx.dataset_payload

    run = wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        mode=wandb_cfg.mode,
        dir=str(ctx.paths.root),
        tags=list(wandb_cfg.tags)
        + (extra_tags if extra_tags is not None else ["sweep-trial"]),
        group=group,
        reinit=True,
    )
    trial_dir = ctx.paths.trial_dir(run.id)
    trial_dir.mkdir(parents=True, exist_ok=True)

    try:
        sweep_sample = dict(run.config) if run.config else {}
        hp = _LUTHParams.merge(defaults, sweep_sample)

        if hp.sampling not in ("nn", "linear"):
            raise TrialFailure(
                f"Unknown sampling '{hp.sampling}'. Use 'nn' or 'linear'."
            )

        fan_in = payload.fan_in
        fan_out = payload.fan_out
        resolutions = hp.resolve_resolutions(fan_in)

        X = payload.train_array[:, :fan_in].astype(np.float32)
        domain = _derive_domain(X, hp, fan_in)

        # Write hparams before any fallible geometry/GPU operations so failed
        # trials always have a readable hparams.json.
        hparams_dict: dict[str, Any] = {
            "resolution": hp.resolution,
            "resolutions": resolutions,
            "sampling": hp.sampling,
            "filling_strategy": hp.filling_strategy,
            "domain": domain,
            "max_size_bytes": defaults.max_size_bytes,
            "fill_batch_size": defaults.fill_batch_size,
        }
        (trial_dir / "hparams.json").write_text(
            json.dumps(hparams_dict, indent=2), encoding="utf-8"
        )

        # Convert uint32 overflow in LUTGeometry to a consistent TrialFailure.
        try:
            geom = LUTGeometry(
                resolutions=resolutions,
                output_dim=fan_out,
                dtype=spy.DataType.float32,
            )
        except ValueError as exc:
            raise TrialFailure(str(exc)) from exc

        lut_bytes = size_bytes(geom)
        lut_mib = lut_bytes / (1024**2)

        # Amend hparams with size info now that geometry is available.
        hparams_dict["size_bytes"] = lut_bytes
        (trial_dir / "hparams.json").write_text(
            json.dumps(hparams_dict, indent=2), encoding="utf-8"
        )

        run.summary["trial/dir"] = str(trial_dir)
        run.summary["trial/shader_id"] = pipeline_cfg.shader_id
        run.summary["trial/target_function"] = pipeline_cfg.target_function
        run.summary["lut/n_cells"] = geom.n_cells
        run.summary["lut/size_bytes"] = lut_bytes
        run.summary["lut/size_mib"] = lut_mib
        run.summary["lut/sampling"] = hp.sampling
        run.summary["lut/resolutions"] = resolutions
        run.summary["lut/dtype"] = geom.dtype_label

        logger.info(
            f"[trial {run.id}] LUT: res={resolutions} sampling={hp.sampling} "
            f"strategy={hp.filling_strategy} fan_in={fan_in} fan_out={fan_out} "
            f"n_cells={geom.n_cells} size={lut_mib:.2f} MiB",
            category=LogCategory.TRAINING,
        )

        if lut_bytes > defaults.max_size_bytes:
            raise TrialFailure(
                f"LUT size {lut_mib:.2f} MiB exceeds max_size_bytes "
                f"({defaults.max_size_bytes / (1024**2):.2f} MiB). "
                "Lower the resolution or raise lut_defaults.max_size_bytes."
            )

        mapping = Mapping.from_domain(domain, clamp=True)

        # --- Fill LUT ---
        if hp.filling_strategy == "nn_dataset":
            raise TrialFailure(
                "filling_strategy='nn_dataset' is temporarily unavailable on the "
                "buffer-based LUT backend. Use 'grid' for now."
            )
        if hp.filling_strategy != "grid":
            raise TrialFailure(
                f"Unknown filling_strategy '{hp.filling_strategy}'. Use 'grid'."
            )

        fill_module = spy.Module.load_from_file(ctx.device, fill_shader_path.as_posix())
        fill_fn_name = f"fill_lut_{ctx.target_info.name}"

        fill_lut = FillableBufferLUT(ctx.device, geom)

        fill_start = time.time()
        _dispatch_batched_fill(
            ctx.device,
            fill_module[fill_fn_name],
            fill_lut,
            mapping,
            n_cells=geom.n_cells,
            batch_size=defaults.fill_batch_size,
            logger=logger,
            trial_id=run.id,
        )
        fill_duration = time.time() - fill_start
        run.summary["lut/fill_duration_s"] = fill_duration
        logger.info(
            f"[trial {run.id}] LUT filled in {fill_duration:.2f}s",
            category=LogCategory.TRAINING,
        )

        # --- Persist LUT (data + geometry + mapping) ---
        lut_path = trial_dir / "lut.npz"
        fill_lut.save(lut_path, mapping=mapping)
        run.summary["lut/npz_path"] = str(lut_path)

        # --- Generate per-trial inference shader ---
        inf_shader_path = (
            ctx.paths.shaders
            / f"{pipeline_cfg.shader_id}_lut_infer_{hp.sampling}_{run.id}.slang"
        )
        generator.generate_lut_inference(
            ctx.canonical_shader_path,
            ctx.target_info,
            inf_shader_path,
            sampling=hp.sampling,
        )

        # --- Inference attachment ---
        ro_lut = (
            fill_lut.to_lerp_buffer_lut()
            if hp.sampling == "linear"
            else fill_lut.to_buffer_lut()
        )

        def _attach(renderer: FragmentRenderer) -> None:
            renderer.attach(BufferLUTAttachment(ro_lut, mapping))

        eval_result = run_evaluation(
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=inf_shader_path,
            render=pipeline_cfg.render,
            eval_config=pipeline_cfg.evaluation,
            trajectory=ctx.evaluation_trajectory,
            attach_inference=_attach,
            output_dir=trial_dir,
            wandb_run=run,
            eval_run_name=run.id,
        )

        objective_cfg = pipeline_cfg.optimization.objective
        objective = build_objective(objective_cfg.name, {"k": objective_cfg.k})
        objective_score = objective.evaluate(
            float(eval_result.error_mean), float(eval_result.speedup_ratio)
        )
        run.summary[f"eval/objectives/{objective.name}"] = objective_score
        run.summary["eval/error_mean"] = float(eval_result.error_mean)
        run.summary["eval/error_std"] = float(eval_result.error_std)
        run.summary["eval/metric_name"] = eval_result.metric_name
        run.summary["eval/speedup_ratio"] = float(eval_result.speedup_ratio)
        run.summary["perf/reference/time_ms_mean"] = float(
            eval_result.reference_time_ms_mean
        )
        run.summary["perf/inference/time_ms_mean"] = float(
            eval_result.inference_time_ms_mean
        )
        run.summary["status"] = "succeeded"

        outcome = TrialOutcome(
            trial_id=run.id,
            status="succeeded",
            error_mean=float(eval_result.error_mean),
            speedup_ratio_mean=float(eval_result.speedup_ratio),
            objective_score=objective_score,
            extra={
                "fill_duration_s": fill_duration,
                "size_bytes": lut_bytes,
                "n_cells": geom.n_cells,
            },
        )
        logger.info(
            f"[trial {run.id}] succeeded — "
            f"{eval_result.metric_name}={outcome.error_mean:.6g}",
            category=LogCategory.TRAINING,
        )
        return outcome

    except (TrialFailure, Exception) as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        message = f"{type(exc).__name__}: {exc}"
        logger.error(
            f"[trial {run.id}] FAILED — {message}",
            category=LogCategory.COMPILATION,
        )
        run.summary["status"] = "failed"
        run.summary["error"] = message
        (trial_dir / "error.txt").write_text(message, encoding="utf-8")
        return TrialOutcome(
            trial_id=run.id,
            status="failed",
            error_mean=None,
            extra={"error": message},
        )
    finally:
        run.finish()
