"""Backend-agnostic evaluation step.

Builds reference + inference renderers from the same shader config and
delegates to :func:`training_loop.evaluation.evaluate_renderer_pair`.
The renderer factory is supplied by the backend so MLP/PySR/LUT can each
attach their own resources.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import slangpy as spy
import wandb

import numpy as np

from common import save_framebuffer_to_image
from common.FramebufferUtils import save_scalar_exr
from common.Logger import LogCategory
from common.SpirvCapture import SpirvCapture
from flip import FLIPTextureMetric, FLIPTextureMetricGPU
from renderer.Renderer import FragmentRenderer
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import (
    EvaluationResult,
    ReferencePerformance,
    evaluate_renderer_pair,
    measure_renderer_performance,
)
from training_loop.metrics import (
    MRSETextureMetric,
    MRSETextureMetricGPU,
    MSETextureMetric,
    MSETextureMetricGPU,
    RMSETextureMetric,
    RMSETextureMetricGPU,
    TextureMetric,
)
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
    if name == "rmse_gpu":
        return RMSETextureMetricGPU(device=device)
    if name == "rmse_cpu":
        return RMSETextureMetric()
    if name == "mrse_gpu":
        return MRSETextureMetricGPU(device=device)
    if name == "mrse_cpu":
        return MRSETextureMetric()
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


def _retarget_trajectory_resolution(
    trajectory: EvaluationTrajectory, width: int, height: int
) -> EvaluationTrajectory:
    """Copy *trajectory* with every ``iResolution`` forced to ``width × height``.

    The renderer binds whatever ``iResolution`` the uniforms carry — it never
    derives it from the framebuffer. The trajectory bakes ``iResolution`` once at
    build time (from the ``render`` size), so rendering it into a differently
    sized framebuffer (``correctness_resolution`` override, or an older run
    replayed at a new resolution via ``evaluate_candidate``) leaves the shader
    with a mismatched aspect ratio and stretches the output. Forcing
    ``iResolution`` to the actual evaluation resolution keeps the two in sync.
    The pixel-aspect/depth third component is preserved when present, else 1.0.
    """
    retargeted: list[dict[str, Any]] = []
    for uniforms in trajectory.uniforms:
        out = dict(uniforms)
        prev = out.get("iResolution")
        depth = (
            float(prev[2])
            if isinstance(prev, (tuple, list)) and len(prev) >= 3
            else 1.0
        )
        out["iResolution"] = (float(width), float(height), depth)
        retargeted.append(out)
    return EvaluationTrajectory(uniforms=retargeted)


def _save_eval_report(result: EvaluationResult, path: Path) -> None:
    payload = asdict(result)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _resolve_eval_resolution(
    render: RenderConfig, eval_config: EvaluationConfig
) -> tuple[int, int]:
    """Evaluation resolution: ``correctness_resolution`` overrides the render size."""
    cr = eval_config.correctness_resolution
    return cr if cr is not None else (render.width, render.height)


def measure_reference_performance(
    *,
    device: spy.Device,
    shader_config: ShaderConfig,
    canonical_shader_path: Path,
    render: RenderConfig,
    eval_config: EvaluationConfig,
    trajectory: EvaluationTrajectory,
    output_path: Path,
    spirv_capture: SpirvCapture | None = None,
) -> ReferencePerformance:
    """Measure the reference shader's per-step render time once, for reuse.

    Uses the ``evaluation.reference`` frame budget (typically larger than the
    per-candidate one) at the same resolution and retargeted trajectory as
    :func:`run_evaluation`, so the stored per-step means are a valid speedup
    denominator for every candidate. Writes the JSON report to *output_path*.

    With ``spirv_capture`` set, this pass's reference compile is dumped under the
    label ``reference_timing`` — the timed pipeline is a separate program object
    from the one :func:`run_evaluation` builds, so archiving both lets the
    manifest confirm the two compiles produced identical SPIR-V.
    """
    logger = log()
    ref_cfg = eval_config.reference
    eval_w, eval_h = _resolve_eval_resolution(render, eval_config)
    trajectory = _retarget_trajectory_resolution(trajectory, eval_w, eval_h)

    logger.info(
        f"Measuring reference performance over {len(trajectory)} step(s) at "
        f"{eval_w}x{eval_h} (startup={ref_cfg.startup_frames}, "
        f"warmup={ref_cfg.warmup_per_step}, frames={ref_cfg.measurement_frames}).",
        category=LogCategory.EVALUATION,
    )

    ref = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=eval_w,
        height=eval_h,
        slang_path_override=canonical_shader_path,
        link_options=(
            spirv_capture.link_options("reference_timing", canonical_shader_path)
            if spirv_capture is not None
            else None
        ),
    )

    start = time.perf_counter()
    step_perfs = measure_renderer_performance(
        renderer=ref,
        trajectory=trajectory,
        startup_frames=ref_cfg.startup_frames,
        warmup_per_step=ref_cfg.warmup_per_step,
        measurement_frames=ref_cfg.measurement_frames,
        device=device,
    )
    duration = time.perf_counter() - start

    performance = ReferencePerformance.from_step_perfs(
        step_perfs,
        resolution=(eval_w, eval_h),
        startup_frames=ref_cfg.startup_frames,
        warmup_per_step=ref_cfg.warmup_per_step,
        measurement_frames=ref_cfg.measurement_frames,
        total_duration_s=duration,
    )

    payload = performance.to_dict()
    payload["measured_at"] = datetime.now().isoformat(timespec="seconds")
    output_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    logger.info(
        f"  reference time_ms_mean={performance.time_ms_mean:.4f} "
        f"(min={performance.time_ms_min:.4f}, max={performance.time_ms_max:.4f}) "
        f"in {duration:.1f}s — report: {output_path}",
        category=LogCategory.EVALUATION,
    )
    return performance


def append_reference_drift(
    *,
    initial: ReferencePerformance,
    post: ReferencePerformance,
    report_path: Path,
) -> None:
    """Embed a ``drift_vs_initial`` block into the post-sweep reference report.

    Diagnostic only — trial speedups always use the initial measurement. A
    large relative delta means the GPU clock/thermal state changed between the
    start and end of the sweep, so speedups carry a systematic bias.
    """
    logger = log()
    initial_mean = initial.time_ms_mean
    delta_ms = post.time_ms_mean - initial_mean
    rel_delta = delta_ms / initial_mean if initial_mean > 0.0 else float("inf")
    per_step_rel = [
        (float(p["mean_ms"]) - float(i["mean_ms"])) / float(i["mean_ms"])
        if float(i["mean_ms"]) > 0.0
        else float("inf")
        for i, p in zip(initial.steps, post.steps)
    ]

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["drift_vs_initial"] = {
        "initial_time_ms_mean": initial_mean,
        "post_time_ms_mean": post.time_ms_mean,
        "delta_ms": delta_ms,
        "relative_delta": rel_delta,
        "per_step_relative_delta": per_step_rel,
    }
    report_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    message = (
        f"Reference drift check: {initial_mean:.4f} ms -> "
        f"{post.time_ms_mean:.4f} ms ({rel_delta:+.2%})."
    )
    if abs(rel_delta) > 0.05:
        logger.warn(message, category=LogCategory.EVALUATION)
    else:
        logger.info(message, category=LogCategory.EVALUATION)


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
    reference_performance: ReferencePerformance | None = None,
    spirv_capture: SpirvCapture | None = None,
) -> EvaluationResult:
    """Render reference vs. inference, measuring correctness and performance.

    Both metrics are measured at a single evaluation resolution so render time
    and error are directly comparable: ``correctness_resolution`` when set,
    otherwise the ``render`` resolution (which also drives dataset collection).
    The backend supplies ``attach_inference`` to wire its model/resources onto
    the inference renderer.

    When ``reference_performance`` (from :func:`measure_reference_performance`)
    is given, only the inference renderer is timed and every candidate shares
    the same precomputed reference times as its speedup denominator.

    With ``spirv_capture`` set, the SPIR-V of both renderers is archived under
    the labels ``reference`` and ``candidate`` as a side effect of building
    them — see :mod:`common.SpirvCapture`.
    """
    logger = log()

    # Evaluation resolution: correctness_resolution overrides the render-size
    # default. One renderer pair serves both correctness and performance so the
    # error metric and render time are measured at the same resolution.
    eval_w, eval_h = _resolve_eval_resolution(render, eval_config)

    if reference_performance is not None:
        if reference_performance.resolution != (eval_w, eval_h):
            raise PipelineError(
                "Precomputed reference performance was measured at "
                f"{reference_performance.resolution[0]}x"
                f"{reference_performance.resolution[1]} but this evaluation "
                f"runs at {eval_w}x{eval_h}."
            )
        if reference_performance.num_trajectory_steps != len(trajectory):
            raise PipelineError(
                "Precomputed reference performance covers "
                f"{reference_performance.num_trajectory_steps} trajectory "
                f"step(s) but this evaluation has {len(trajectory)}."
            )

    # Keep the shader's iResolution in lockstep with the framebuffer so output
    # is never stretched (see _retarget_trajectory_resolution).
    trajectory = _retarget_trajectory_resolution(trajectory, eval_w, eval_h)

    ref = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=eval_w,
        height=eval_h,
        slang_path_override=canonical_shader_path,
        link_options=(
            spirv_capture.link_options("reference", canonical_shader_path)
            if spirv_capture is not None
            else None
        ),
    )
    inf = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=eval_w,
        height=eval_h,
        slang_path_override=inference_shader_path,
        link_options=(
            spirv_capture.link_options("candidate", inference_shader_path)
            if spirv_capture is not None
            else None
        ),
    )
    attach_inference(inf)

    metric = _build_metric(eval_config.metric, device)

    # Still images — rendered at the evaluation resolution from the configured point.
    # When the metric is FLIP we additionally save the per-pixel error map as EXR.
    still_idx = round(eval_config.image_trajectory_point * (len(trajectory) - 1))
    still_uniforms = trajectory[still_idx]
    is_flip = metric.name.startswith("flip")

    if eval_config.save_reference_image or eval_config.save_inference_image or is_flip:
        ref_still = ref.render(still_uniforms)
        if eval_config.save_reference_image:
            save_framebuffer_to_image(ref_still, str(output_dir / "reference.exr"))
        inf_still = inf.render(still_uniforms)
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
        correctness_reference_renderer=ref,
        correctness_inference_renderer=inf,
        performance_reference_renderer=ref,
        performance_inference_renderer=inf,
        metric=metric,
        trajectory=trajectory,
        startup_frames=eval_config.startup_frames,
        warmup_per_step=eval_config.warmup_per_step,
        measurement_frames=eval_config.measurement_frames,
        reference_performance=reference_performance,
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
