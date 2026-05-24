"""Backend-agnostic evaluation step.

Builds reference + inference renderers from the same shader config and
delegates to :func:`training_loop.evaluation.evaluate_renderer_pair`.
The renderer factory is supplied by the backend so MLP/PySR/LUT can each
attach their own resources.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import slangpy as spy
import wandb

import numpy as np

from common import save_framebuffer_to_image
from common.FramebufferUtils import save_scalar_exr
from common.Logger import LogCategory
from flip import FLIPTextureMetric, FLIPTextureMetricGPU
from renderer.Renderer import FragmentRenderer
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import EvaluationResult, evaluate_renderer_pair
from training_loop.metrics import MSETextureMetric, MSETextureMetricGPU, TextureMetric
from training_loop.trajectory import EvaluationTrajectory

from .config import EvaluationConfig, RenderConfig
from .errors import PipelineError
from .runtime import log


# Sentinel: backend gets the bare renderer and wires its inference resources.
InferenceRendererBuilder = Callable[[FragmentRenderer], None]


def _build_metric(name: str, device: spy.Device) -> TextureMetric:
    if name == "mse_gpu":
        return MSETextureMetricGPU(device=device)
    if name == "mse_cpu":
        return MSETextureMetric()
    if name == "flip_gpu":
        return FLIPTextureMetricGPU(device=device)
    if name == "flip_cpu":
        return FLIPTextureMetric()
    raise PipelineError(f"Unknown evaluation metric '{name}'.")


def _save_flip_error_map(
    metric: TextureMetric,
    *,
    reference_texture: spy.Texture,
    inference_texture: spy.Texture,
    path: Path,
) -> None:
    """Extract the scalar FLIP error map and write it as a 1-channel float32 EXR.

    Works for both GPU and CPU FLIP metric instances by duck-typing on the
    method the GPU class exposes (compute_with_maps) vs. CPU (compute_with_map).
    """
    if isinstance(metric, FLIPTextureMetricGPU):
        result = metric.compute_with_maps(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
        scalar_map = FLIPTextureMetricGPU.error_map_to_scalar_numpy(result.error_map)
    elif isinstance(metric, FLIPTextureMetric):
        cpu_result = metric.compute_with_map(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
        # NVlabs flip_evaluator returns a magma-colored map for applyMagma=True;
        # re-run with applyMagma=False to get a 1-channel scalar map.
        scalar_metric = FLIPTextureMetric(
            inputs_srgb=metric.inputs_srgb,
            apply_magma=False,
            viewing_conditions=metric.viewing_conditions,
        )
        scalar_result = scalar_metric.compute_with_map(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
        # scalar map may be HxW or HxWx1; squeeze trailing singleton dims.
        scalar_map = np.asarray(scalar_result.error_map, dtype=np.float32)
        if scalar_map.ndim == 3 and scalar_map.shape[-1] == 1:
            scalar_map = scalar_map[..., 0]
        elif scalar_map.ndim == 3:
            # Fallback: collapse channels by mean (shouldn't happen with applyMagma=False).
            scalar_map = scalar_map.mean(axis=-1)
        # cpu_result is unused but kept to ensure the colored map call also succeeded.
        del cpu_result
    else:
        return

    save_scalar_exr(scalar_map, path)


def _save_eval_report(result: EvaluationResult, path: Path) -> None:
    payload = asdict(result)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_evaluation(
    *,
    device: spy.Device,
    shader_config: ShaderConfig,
    canonical_shader_path: Path,
    inference_shader_path: Path,
    render: RenderConfig,
    eval_config: EvaluationConfig,
    trajectory: EvaluationTrajectory,
    attach_inference: InferenceRendererBuilder,
    output_dir: Path,
    wandb_run: wandb.Run | None,
    eval_run_name: str,
) -> EvaluationResult:
    """Render reference vs. inference, measure correctness then performance.

    Two renderer pairs may be created when ``correctness_resolution`` differs
    from ``render`` resolution.  The backend supplies ``attach_inference`` to
    wire its model/resources onto every inference renderer.
    """
    logger = log()

    # Performance renderers — always at the configured render resolution.
    perf_ref = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=render.width,
        height=render.height,
        slang_path_override=canonical_shader_path,
    )
    perf_inf = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=render.width,
        height=render.height,
        slang_path_override=inference_shader_path,
    )
    attach_inference(perf_inf)

    # Correctness renderers — separate pair only when resolution differs.
    cr = eval_config.correctness_resolution
    if cr is not None and cr != (render.width, render.height):
        corr_ref = create_renderer_from_config(
            device=device,
            config=shader_config,
            width=cr[0],
            height=cr[1],
            slang_path_override=canonical_shader_path,
        )
        corr_inf = create_renderer_from_config(
            device=device,
            config=shader_config,
            width=cr[0],
            height=cr[1],
            slang_path_override=inference_shader_path,
        )
        attach_inference(corr_inf)
    else:
        corr_ref = perf_ref
        corr_inf = perf_inf

    metric = _build_metric(eval_config.metric, device)

    # Still images — rendered at correctness resolution from the configured point.
    # When the metric is FLIP we additionally save the per-pixel error map as EXR.
    still_idx = round(eval_config.image_trajectory_point * (len(trajectory) - 1))
    still_uniforms = trajectory[still_idx]
    is_flip = metric.name.startswith("flip")

    if eval_config.save_reference_image or eval_config.save_inference_image or is_flip:
        ref_still = corr_ref.render(still_uniforms)
        if eval_config.save_reference_image:
            save_framebuffer_to_image(ref_still, str(output_dir / "reference.exr"))
        inf_still = corr_inf.render(still_uniforms)
        if eval_config.save_inference_image:
            save_framebuffer_to_image(inf_still, str(output_dir / "inference.exr"))
        if is_flip:
            try:
                _save_flip_error_map(
                    metric,
                    reference_texture=ref_still,
                    inference_texture=inf_still,
                    path=output_dir / "error_map.exr",
                )
            except Exception as exc:  # noqa: BLE001 - non-fatal diagnostic
                logger.warn(
                    f"Failed to save FLIP error map: {exc}",
                    category=LogCategory.EVALUATION,
                )

    logger.info(
        f"Evaluating '{eval_run_name}' over {len(trajectory)} trajectory step(s).",
        category=LogCategory.EVALUATION,
    )

    if wandb_run is None:
        raise PipelineError(
            "run_evaluation needs an active wandb run "
            "(pass wandb_run=run from the trial)."
        )

    result = evaluate_renderer_pair(
        correctness_reference_renderer=corr_ref,
        correctness_inference_renderer=corr_inf,
        performance_reference_renderer=perf_ref,
        performance_inference_renderer=perf_inf,
        metric=metric,
        trajectory=trajectory,
        warmup_per_step=eval_config.warmup_per_step,
        measurement_frames=eval_config.measurement_frames,
        run=wandb_run,
        device=device,
    )
    _save_eval_report(result, output_dir / "eval_report.json")
    logger.info(
        f"  {result.metric_name}={result.error_mean:.6g}  "
        f"speedup={result.speedup_ratio:.3f}x",
        category=LogCategory.EVALUATION,
    )
    return result
