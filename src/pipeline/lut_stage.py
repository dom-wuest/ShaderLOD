"""LUT surrogate backend.

Fills a multi-dimensional lookup table on the GPU by evaluating the
target function on a regular grid (one cell per thread, dispatched in
batches via a uniform offset), uploads the resulting buffer as a
``BufferLUT`` / ``LerpBufferLUT``, and evaluates it against the canonical
shader. Each "trial" is one combination of (resolution, sampling,
filling_strategy). The runner owns per-trial failure isolation.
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
from slangpy.experimental.gridarg import grid

from adapter.BufferLUTAttachment import BufferLUTAttachment
from common.Logger import LogCategory
from lut_buffer import (
    FillableBufferLUT,
    LUTGeometry,
    Mapping,
    size_bytes,
)
from renderer.Renderer import FragmentRenderer
from shader_parsing.generator import ShaderVariantGenerator

from .config import LUTDefaults, PipelineConfig
from .dataset_stage import DatasetPayload
from .errors import TrialFailure
from .evaluation_stage import run_evaluation
from .hpo import (
    HpoResult,
    HpoSpec,
    TrialContext,
    TrialOutcome,
    TrialSuggestion,
    run_hpo,
)
from .objectives import build_objective
from .runtime import log
from .surrogate import ModelContext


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
    def merge(cls, defaults: LUTDefaults, sample: dict[str, Any]) -> "_LUTHParams":
        raw_res = sample.get("resolution", defaults.resolution)
        if isinstance(raw_res, (list, tuple)):
            resolution: list[int] | int = [int(r) for r in raw_res]
        else:
            resolution = int(raw_res)
        return cls(
            resolution=resolution,
            sampling=str(sample.get("sampling", defaults.sampling)),
            filling_strategy=str(
                sample.get("filling_strategy", defaults.filling_strategy)
            ),
            domain=defaults.domain,
        )

    def resolve_resolutions(self, input_dim: int) -> list[int]:
        """Broadcast a scalar resolution to a list of length *input_dim*."""
        if isinstance(self.resolution, list):
            if len(self.resolution) != input_dim:
                raise TrialFailure(
                    f"model.lut.resolution has {len(self.resolution)} entries "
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
    """Dispatch the auto-generated fill function in batches."""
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
                f"model.lut.domain has {len(hp.domain)} entries "
                f"but target function has input_dim={input_dim}."
            )
        for lo, hi in hp.domain:
            if hi <= lo:
                raise TrialFailure(
                    f"model.lut.domain entry [{lo}, {hi}] is invalid (hi <= lo)."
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


# ---------------------------------------------------------------------------
# Trial body
# ---------------------------------------------------------------------------


class _LUTStageState:
    """Per-stage state shared by every trial.

    The fill shader only depends on the target function signature, so it
    is generated once per HPO run rather than per trial.
    """

    def __init__(
        self,
        *,
        fill_shader_path: Path,
        generator: ShaderVariantGenerator,
    ) -> None:
        self.fill_shader_path = fill_shader_path
        self.generator = generator


def _make_lut_trial_body(state: _LUTStageState):
    def _body(suggestion: TrialSuggestion, ctx: TrialContext) -> TrialOutcome:
        logger = log()
        pipeline_cfg: PipelineConfig = ctx.pipeline_cfg
        defaults = pipeline_cfg.model.lut
        payload: DatasetPayload = ctx.dataset_payload
        run = ctx.wandb_run
        trial_id = suggestion.trial_id
        trial_dir = ctx.paths.trial_dir(trial_id)

        hp = _LUTHParams.merge(defaults, suggestion.params)

        if hp.sampling not in ("nn", "linear"):
            raise TrialFailure(
                f"Unknown sampling '{hp.sampling}'. Use 'nn' or 'linear'."
            )

        fan_in = payload.fan_in
        fan_out = payload.fan_out
        resolutions = hp.resolve_resolutions(fan_in)

        X = payload.train_array[:, :fan_in].astype(np.float32)
        domain = _derive_domain(X, hp, fan_in)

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

        hparams_dict["size_bytes"] = lut_bytes
        (trial_dir / "hparams.json").write_text(
            json.dumps(hparams_dict, indent=2), encoding="utf-8"
        )

        run.summary["lut/n_cells"] = geom.n_cells
        run.summary["lut/size_bytes"] = lut_bytes
        run.summary["lut/size_mib"] = lut_mib
        run.summary["lut/sampling"] = hp.sampling
        run.summary["lut/resolutions"] = resolutions
        run.summary["lut/dtype"] = geom.dtype_label

        logger.info(
            f"[trial {trial_id}] LUT: res={resolutions} sampling={hp.sampling} "
            f"strategy={hp.filling_strategy} fan_in={fan_in} fan_out={fan_out} "
            f"n_cells={geom.n_cells} size={lut_mib:.2f} MiB",
            category=LogCategory.TRAINING,
        )

        if lut_bytes > defaults.max_size_bytes:
            raise TrialFailure(
                f"LUT size {lut_mib:.2f} MiB exceeds max_size_bytes "
                f"({defaults.max_size_bytes / (1024**2):.2f} MiB). "
                "Lower the resolution or raise model.lut.max_size_bytes."
            )

        mapping = Mapping.from_domain(domain, clamp=True)

        if hp.filling_strategy == "nn_dataset":
            raise TrialFailure(
                "filling_strategy='nn_dataset' is temporarily unavailable on the "
                "buffer-based LUT backend. Use 'grid' for now."
            )
        if hp.filling_strategy != "grid":
            raise TrialFailure(
                f"Unknown filling_strategy '{hp.filling_strategy}'. Use 'grid'."
            )

        fill_module = spy.Module.load_from_file(
            ctx.device, state.fill_shader_path.as_posix()
        )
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
            trial_id=trial_id,
        )
        fill_duration = time.time() - fill_start
        run.summary["lut/fill_duration_s"] = fill_duration
        logger.info(
            f"[trial {trial_id}] LUT filled in {fill_duration:.2f}s",
            category=LogCategory.TRAINING,
        )

        # Non-finite diagnostic: count cells whose target evaluation produced
        # NaN/inf. These are stored verbatim (no sanitization in the fill path)
        # and surface as artefacts at inference — especially under linear
        # sampling, where one bad cell poisons its 2^IN-cell neighborhood.
        filled = fill_lut.download()  # shape (*resolutions, OUT)
        flat = filled.reshape(-1, geom.output_dim)
        finite_mask = np.isfinite(flat)
        nan_count = int(np.isnan(flat).sum())
        inf_count = int(np.isinf(flat).sum())
        bad_cells = int((~finite_mask.all(axis=1)).sum())
        bad_frac = bad_cells / geom.n_cells
        finite_vals = flat[finite_mask]
        finite_min = float(finite_vals.min()) if finite_vals.size else float("nan")
        finite_max = float(finite_vals.max()) if finite_vals.size else float("nan")

        run.summary["lut/nonfinite_cells"] = bad_cells
        run.summary["lut/nonfinite_frac"] = bad_frac
        run.summary["lut/nan_count"] = nan_count
        run.summary["lut/inf_count"] = inf_count
        run.summary["lut/finite_min"] = finite_min
        run.summary["lut/finite_max"] = finite_max

        nonfinite_msg = (
            f"[trial {trial_id}] LUT fill: {bad_cells}/{geom.n_cells} cells "
            f"non-finite ({bad_frac:.2%}) — nan={nan_count} inf={inf_count}; "
            f"finite range [{finite_min:.4g}, {finite_max:.4g}]"
        )
        if bad_cells > 0:
            logger.warn(nonfinite_msg, category=LogCategory.TRAINING)
        else:
            logger.info(nonfinite_msg, category=LogCategory.TRAINING)

        lut_path = trial_dir / "lut.npz"
        fill_lut.save(lut_path, mapping=mapping, data=filled)
        run.summary["lut/npz_path"] = str(lut_path)

        inf_shader_path = (
            ctx.paths.shaders
            / f"{pipeline_cfg.shader_id}_lut_infer_{hp.sampling}_{trial_id}.slang"
        )
        state.generator.generate_lut_inference(
            ctx.canonical_shader_path,
            ctx.target_info,
            inf_shader_path,
            sampling=hp.sampling,
        )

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
            eval_run_name=trial_id,
            reference_performance=ctx.reference_performance,
        )

        metrics: dict[str, float] = {
            "error": float(eval_result.error_mean),
            "speedup": float(eval_result.speedup_ratio),
            "error_std": float(eval_result.error_std),
            "reference_time_ms_mean": float(eval_result.reference_time_ms_mean),
            "inference_time_ms_mean": float(eval_result.inference_time_ms_mean),
        }
        run.summary["eval/metric_name"] = eval_result.metric_name
        run.summary["perf/reference/time_ms_mean"] = metrics["reference_time_ms_mean"]
        run.summary["perf/inference/time_ms_mean"] = metrics["inference_time_ms_mean"]

        logger.info(
            f"[trial {trial_id}] succeeded — "
            f"{eval_result.metric_name}={metrics['error']:.6g}  "
            f"speedup={metrics['speedup']:.3f}x",
            category=LogCategory.TRAINING,
        )
        return TrialOutcome(
            trial_id=trial_id,
            status="succeeded",
            metrics=metrics,
            extra={
                "fill_duration_s": fill_duration,
                "size_bytes": lut_bytes,
                "n_cells": geom.n_cells,
                "nonfinite_cells": bad_cells,
                "nonfinite_frac": bad_frac,
            },
        )

    return _body


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------


class LUTStage:
    """Hand off LUT trials to :func:`run_hpo`."""

    name = "lut"

    def optimize(self, ctx: ModelContext) -> HpoResult:
        logger = log()

        generator = ShaderVariantGenerator()
        fill_shader_path = ctx.paths.shaders / f"{ctx.config.shader_id}_lut_fill.slang"
        generator.generate_lut_fill(
            ctx.canonical_shader_path, ctx.target_info, fill_shader_path
        )
        logger.info(
            f"Generated LUT fill shader: {fill_shader_path}",
            category=LogCategory.COMPILATION,
        )
        state = _LUTStageState(fill_shader_path=fill_shader_path, generator=generator)

        spec = _build_hpo_spec(ctx.config)
        trial_ctx = TrialContext(
            pipeline_cfg=ctx.config,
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
        )
        return run_hpo(
            spec=spec,
            ctx=trial_ctx,
            trial_fn=_make_lut_trial_body(state),
            backend_name=self.name,
        )


def _build_hpo_spec(config: PipelineConfig) -> HpoSpec:
    """Mirror of mlp_stage._build_hpo_spec — duplicated to avoid a cycle.

    Both backends produce the same HpoSpec shape from ``config.hpo``;
    keeping the duplication local trades 20 lines for cleaner imports.
    """
    hpo = config.hpo
    objective = None
    if hpo.objective.mode == "single":
        objective = build_objective(
            hpo.objective.formula_name, {"k": hpo.objective.formula_k}
        )
    return HpoSpec(
        optimizer=hpo.optimizer,
        strategy=hpo.strategy,
        trials=hpo.trials,
        parameters=list(hpo.parameters),
        objective_mode=hpo.objective.mode,
        objective=objective,
        constraints=hpo.constraints,
        wandb=dict(hpo.wandb),
        ax=dict(hpo.ax),
    )
