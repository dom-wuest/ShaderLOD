"""LUT surrogate backend.

Fills a multi-dimensional lookup table (either from the training dataset via
nearest-neighbour search, or by GPU-evaluating the target function on a
regular grid), uploads it as GPU texture(s), and evaluates it against the
canonical shader.

Like the MLP backend, W&B is used to log each trial.  No training loop runs;
a "trial" is one combination of (resolution, sampling, filling_strategy).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import wandb

from adapter.LUTAttachment import LUTRenderAttachment
from common.Logger import LogCategory
from lut.autogen import LUTAutoGen
from lut.buffer import LUTBufferConfig
from lut.fill_cpu import fill_from_dataset
from lut.fill_gpu import fill_from_target_buffered
from lut.texture import LUTTexture
from renderer.Renderer import FragmentRenderer
from shader_parsing.generator import ShaderVariantGenerator

from .config import LUTDefaults, PipelineConfig
from .efficiency import compute_efficiency_score, sweep_metric_for_objective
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
            domain=defaults.domain,  # domain override is not swept; comes from config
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

        # Generate the LUT inference shader once for this run.
        # (The autogen header written per-trial is what actually varies.)
        generator = ShaderVariantGenerator()
        lut_infer_path = ctx.paths.shaders / f"{ctx.config.shader_id}_lut_infer.slang"
        generator.generate_lut_inference(
            ctx.canonical_shader_path, ctx.target_info, lut_infer_path
        )
        logger.info(
            f"Generated LUT inference shader: {lut_infer_path}",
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
                    lut_infer_path=lut_infer_path,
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
                        ctx.config.optimization.objective.name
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
                    lut_infer_path=lut_infer_path,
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
        objective_name = ctx.config.optimization.objective.name
        if objective_name == "mse_mean":
            best = (
                min(
                    succeeded,
                    key=lambda o: (
                        o.objective_score
                        if o.objective_score is not None
                        else float("inf")
                    ),
                )
                if succeeded
                else None
            )
        else:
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
    lut_infer_path: Path,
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

        hparams_dict = {
            "resolution": hp.resolution,
            "sampling": hp.sampling,
            "filling_strategy": hp.filling_strategy,
            "domain": hp.domain,
        }
        (trial_dir / "hparams.json").write_text(
            json.dumps(hparams_dict, indent=2), encoding="utf-8"
        )

        run.summary["trial/dir"] = str(trial_dir)
        run.summary["trial/shader_id"] = pipeline_cfg.shader_id
        run.summary["trial/target_function"] = pipeline_cfg.target_function

        fan_in = payload.fan_in
        fan_out = payload.fan_out

        resolutions = hp.resolve_resolutions(fan_in)

        X = payload.train_array[:, :fan_in].astype(np.float32)
        Y = payload.train_array[:, fan_in:].astype(np.float32)

        domain = _derive_domain(X, hp, fan_in)

        logger.info(
            f"[trial {run.id}] LUT: res={resolutions} sampling={hp.sampling} "
            f"strategy={hp.filling_strategy} fan_in={fan_in} fan_out={fan_out}",
            category=LogCategory.TRAINING,
        )

        cfg = LUTBufferConfig(
            input_dim=fan_in,
            output_dim=fan_out,
            resolutions=resolutions,
            in_domain=domain,
        )

        # --- Fill LUT ---
        fill_start = time.time()
        if hp.filling_strategy == "nn_dataset":
            lut_buf = fill_from_dataset(cfg, X, Y)
        elif hp.filling_strategy == "grid":
            import slangpy as spy

            generator = ShaderVariantGenerator()
            fill_shader_path = (
                ctx.paths.shaders / f"{pipeline_cfg.shader_id}_lut_fill.slang"
            )
            generator.generate_lut_fill(
                ctx.canonical_shader_path, ctx.target_info, fill_shader_path
            )
            fill_module = spy.Module.load_from_file(
                ctx.device, fill_shader_path.as_posix()
            )
            fn_name = f"fill_lut_{ctx.target_info.name}"
            lut_buf = fill_from_target_buffered(cfg, ctx.device, fill_module, fn_name)
        else:
            raise TrialFailure(
                f"Unknown filling_strategy '{hp.filling_strategy}'. "
                "Use 'grid' or 'nn_dataset'."
            )
        fill_duration = time.time() - fill_start
        run.summary["lut/fill_duration_s"] = fill_duration
        logger.info(
            f"[trial {run.id}] LUT filled in {fill_duration:.2f}s",
            category=LogCategory.TRAINING,
        )

        # --- Persist LUT ---
        lut_path = trial_dir / "lut.npz"
        lut_buf.save(lut_path)
        run.summary["lut/npz_path"] = str(lut_path)
        run.summary["lut/n_cells"] = cfg.n_cells

        # --- Upload to GPU texture ---
        lut_tex = LUTTexture(ctx.device, lut_buf)

        # Write per-trial header copy for debugging / reproducibility.
        autogen = LUTAutoGen()
        lut_header_text = autogen.header_text(cfg)
        (trial_dir / "lut_initializer_autogen.h").write_text(
            lut_header_text, encoding="utf-8"
        )

        # Produce a per-trial LUT inference shader with the header inlined so
        # that device.load_program sees a unique path for each trial's LUT
        # configuration, defeating the program cache.
        base_lut_source = lut_infer_path.read_text(encoding="utf-8")
        trial_lut_source = base_lut_source.replace(
            '#include "lut_initializer_autogen.h"', lut_header_text.rstrip("\n"), 1
        )
        trial_lut_infer_path = (
            ctx.paths.shaders / f"{lut_infer_path.stem}_{run.id}{lut_infer_path.suffix}"
        )
        trial_lut_infer_path.write_text(trial_lut_source, encoding="utf-8")

        # --- Inference attachment ---
        linear = hp.sampling == "linear"

        def _attach(renderer: FragmentRenderer) -> None:
            renderer.attach(LUTRenderAttachment(lut_tex, linear=linear))

        eval_result = run_evaluation(
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=trial_lut_infer_path,
            render=pipeline_cfg.render,
            eval_config=pipeline_cfg.evaluation,
            trajectory=ctx.evaluation_trajectory,
            attach_inference=_attach,
            output_dir=trial_dir,
            wandb_run=run,
            eval_run_name=run.id,
        )

        objective = pipeline_cfg.optimization.objective
        efficiency_score = compute_efficiency_score(
            mse_mean=float(eval_result.mse_mean),
            speedup_ratio=float(eval_result.speedup_ratio),
            objective_name=objective.name,
            k=objective.k,
        )
        if objective.name != "mse_mean":
            run.summary[f"eval/efficiency/{objective.name}"] = efficiency_score

        run.summary["eval/mse_mean"] = float(eval_result.mse_mean)
        run.summary["eval/mse_std"] = float(eval_result.mse_std)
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
            mse_mean=float(eval_result.mse_mean),
            speedup_ratio_mean=float(eval_result.speedup_ratio),
            objective_score=efficiency_score,
            extra={"fill_duration_s": fill_duration},
        )
        logger.info(
            f"[trial {run.id}] succeeded — mse_mean={outcome.mse_mean:.6g}",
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
            mse_mean=None,
            extra={"error": message},
        )
    finally:
        run.finish()
