from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, cast

import numpy as np
import slangpy as spy
import wandb

from common.GpuProfiler import GpuProfiler
from renderer.Renderer import FragmentRenderer
from .metrics import TextureMetric, TextureMetricCallable
from .trajectory import EvaluationTrajectory


@dataclass
class _StepPerf:
    mean_ms: float
    min_ms: float
    max_ms: float
    std_ms: float


@dataclass
class EvaluationResult:
    metric_name: str
    num_trajectory_steps: int
    # Correctness — trajectory-level aggregates of per-step error scalar.
    # The metric type is configured (mse_gpu/mse_cpu/flip_gpu/flip_cpu); the name
    # is generic so this dataclass works regardless of which one is active.
    error_mean: float
    error_std: float
    error_min: float
    error_max: float
    # Performance — trajectory-level aggregates of per-step timing means
    measurement_frames_per_step: int
    reference_time_ms_mean: float
    reference_time_ms_min: float
    reference_time_ms_max: float
    inference_time_ms_mean: float
    inference_time_ms_min: float
    inference_time_ms_max: float
    speedup_ratio: float
    total_duration_s: float
    correctness_history: list[dict[str, Any]]
    performance_history: list[dict[str, Any]]


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _resolve_metric_name(metric: TextureMetric | TextureMetricCallable) -> str:
    metric_name = getattr(metric, "name", None)
    if metric_name is not None:
        s = str(metric_name).strip()
        if s:
            return s
    fn_name = getattr(metric, "__name__", None)
    if fn_name is not None:
        s = str(fn_name).strip()
        if s:
            return s
    return type(metric).__name__


def _compute_metric(
    metric: TextureMetric | TextureMetricCallable,
    *,
    reference_texture: spy.Texture,
    inference_texture: spy.Texture,
) -> float:
    if hasattr(metric, "compute"):
        value = metric.compute(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
    else:
        if not callable(metric):
            raise TypeError(
                "metric must define compute(...) or be callable with a texture pair"
            )
        metric_fn = cast(Callable[..., float], metric)
        try:
            value = metric_fn(
                reference_texture=reference_texture,
                inference_texture=inference_texture,
            )
        except TypeError:
            value = metric_fn(reference_texture, inference_texture)
    return float(value)


def _measure_renderer_step(
    *,
    renderer: FragmentRenderer,
    uniforms: dict[str, Any],
    device: spy.Device,
    measurement_frames: int,
) -> list[float]:
    """Render ``measurement_frames`` times under a single profiler window.

    All timestamps are written into one shared query pool and read back with
    a single CPU/GPU sync at the end of the loop — one drain per step+side
    instead of one drain per frame.
    """
    profiler = GpuProfiler(
        device, timestamps_enabled=True, max_regions=max(measurement_frames, 1)
    )
    previous_profiler = renderer.profiler
    previous_region_name = renderer.profiler_region_name
    renderer.set_profiler(profiler, region_name="render_sample")

    try:
        for _ in range(measurement_frames):
            renderer.render(uniforms)
    finally:
        renderer.set_profiler(previous_profiler, region_name=previous_region_name)

    trees = profiler.collect()
    return [t.duration_ms for t in trees if t.duration_ms is not None]


def _step_perf(times: list[float]) -> _StepPerf:
    arr = np.asarray(times, dtype=np.float64)
    return _StepPerf(
        mean_ms=float(np.mean(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        std_ms=float(np.std(arr)),
    )


def _evaluate_correctness(
    *,
    reference_renderer: FragmentRenderer,
    inference_renderer: FragmentRenderer,
    metric: TextureMetric | TextureMetricCallable,
    trajectory: EvaluationTrajectory,
    run: wandb.Run,
    device: spy.Device,
) -> tuple[str, list[float], list[dict[str, Any]]]:
    """Render each trajectory step once (ref + inf), compute metric, log to W&B.

    Returns ``(metric_name, per_step_errors, history)``.
    """
    metric_name = _resolve_metric_name(metric)

    run.define_metric("correctness/step")
    run.define_metric("correctness/*", step_metric="correctness/step")

    errors: list[float] = []
    history: list[dict[str, Any]] = []

    for step_idx, uniforms in enumerate(trajectory.uniforms):
        ref_texture = reference_renderer.render(uniforms)
        device.wait()
        inf_texture = inference_renderer.render(uniforms)
        device.wait()

        error = _compute_metric(
            metric,
            reference_texture=ref_texture,
            inference_texture=inf_texture,
        )

        entry: dict[str, Any] = {
            "correctness/step": step_idx + 1,
            "correctness/error": error,
        }
        run.log(entry)
        errors.append(error)
        history.append(entry)

    return metric_name, errors, history


def _evaluate_performance(
    *,
    reference_renderer: FragmentRenderer,
    inference_renderer: FragmentRenderer,
    trajectory: EvaluationTrajectory,
    warmup_per_step: int,
    measurement_frames: int,
    run: wandb.Run,
    device: spy.Device,
) -> tuple[list[_StepPerf], list[_StepPerf], list[dict[str, Any]]]:
    """Per-step: M discarded warmup renders, then N timed renders for each renderer.

    Returns ``(ref_step_perfs, inf_step_perfs, history)``.
    """
    run.define_metric("perf/step")
    run.define_metric("perf/*", step_metric="perf/step")

    ref_step_perfs: list[_StepPerf] = []
    inf_step_perfs: list[_StepPerf] = []
    history: list[dict[str, Any]] = []

    for step_idx, uniforms in enumerate(trajectory.uniforms):
        # Reference: warmup then measure
        for _ in range(warmup_per_step):
            reference_renderer.render(uniforms)
            device.wait()
        ref_times = _measure_renderer_step(
            renderer=reference_renderer,
            uniforms=uniforms,
            device=device,
            measurement_frames=measurement_frames,
        )

        # Inference: warmup then measure
        for _ in range(warmup_per_step):
            inference_renderer.render(uniforms)
            device.wait()
        inf_times = _measure_renderer_step(
            renderer=inference_renderer,
            uniforms=uniforms,
            device=device,
            measurement_frames=measurement_frames,
        )

        ref_perf = _step_perf(ref_times)
        inf_perf = _step_perf(inf_times)

        entry: dict[str, Any] = {
            "perf/step": step_idx + 1,
            "perf/reference/mean_ms": ref_perf.mean_ms,
            "perf/reference/min_ms": ref_perf.min_ms,
            "perf/reference/max_ms": ref_perf.max_ms,
            "perf/reference/std_ms": ref_perf.std_ms,
            "perf/inference/mean_ms": inf_perf.mean_ms,
            "perf/inference/min_ms": inf_perf.min_ms,
            "perf/inference/max_ms": inf_perf.max_ms,
            "perf/inference/std_ms": inf_perf.std_ms,
        }
        run.log(entry)
        ref_step_perfs.append(ref_perf)
        inf_step_perfs.append(inf_perf)
        history.append(entry)

    return ref_step_perfs, inf_step_perfs, history


def evaluate_renderer_pair(
    *,
    correctness_reference_renderer: FragmentRenderer,
    correctness_inference_renderer: FragmentRenderer,
    performance_reference_renderer: FragmentRenderer,
    performance_inference_renderer: FragmentRenderer,
    metric: TextureMetric | TextureMetricCallable,
    trajectory: EvaluationTrajectory,
    warmup_per_step: int,
    measurement_frames: int,
    run: wandb.Run,
    device: spy.Device,
) -> EvaluationResult:
    if len(trajectory) == 0:
        raise ValueError("trajectory must contain at least one frame")

    start = time.perf_counter()

    metric_name, errors, correctness_history = _evaluate_correctness(
        reference_renderer=correctness_reference_renderer,
        inference_renderer=correctness_inference_renderer,
        metric=metric,
        trajectory=trajectory,
        run=run,
        device=device,
    )

    ref_step_perfs, inf_step_perfs, performance_history = _evaluate_performance(
        reference_renderer=performance_reference_renderer,
        inference_renderer=performance_inference_renderer,
        trajectory=trajectory,
        warmup_per_step=warmup_per_step,
        measurement_frames=measurement_frames,
        run=run,
        device=device,
    )

    total_duration_s = time.perf_counter() - start

    errors_arr = np.asarray(errors, dtype=np.float64)
    error_mean = float(np.mean(errors_arr))
    error_std = float(np.std(errors_arr))
    error_min = float(np.min(errors_arr))
    error_max = float(np.max(errors_arr))

    ref_means = np.asarray([p.mean_ms for p in ref_step_perfs], dtype=np.float64)
    inf_means = np.asarray([p.mean_ms for p in inf_step_perfs], dtype=np.float64)
    ref_time_mean = float(np.mean(ref_means))
    ref_time_min = float(np.min(ref_means))
    ref_time_max = float(np.max(ref_means))
    inf_time_mean = float(np.mean(inf_means))
    inf_time_min = float(np.min(inf_means))
    inf_time_max = float(np.max(inf_means))
    speedup_ratio = (
        ref_time_mean / inf_time_mean if inf_time_mean > 0.0 else float("inf")
    )

    run.summary["eval/metric_name"] = metric_name
    run.summary["eval/num_steps"] = len(trajectory)
    run.summary["eval/error_mean"] = error_mean
    run.summary["eval/error_std"] = error_std
    run.summary["eval/error_min"] = error_min
    run.summary["eval/error_max"] = error_max
    # PSNR / log_mse are only meaningful for MSE-family metrics (PSNR formula
    # bakes in `10*log10(1/MSE)` and assumes a power-ratio interpretation).
    if metric_name.startswith("mse"):
        _EPS = 1e-10
        run.summary["eval/psnr"] = 10.0 * math.log10(1.0 / max(error_mean, _EPS))
        run.summary["eval/log_mse"] = math.log10(max(error_mean, _EPS))
    run.summary["perf/reference/time_ms_mean"] = ref_time_mean
    run.summary["perf/reference/time_ms_min"] = ref_time_min
    run.summary["perf/reference/time_ms_max"] = ref_time_max
    run.summary["perf/inference/time_ms_mean"] = inf_time_mean
    run.summary["perf/inference/time_ms_min"] = inf_time_min
    run.summary["perf/inference/time_ms_max"] = inf_time_max
    run.summary["eval/speedup_ratio"] = speedup_ratio
    run.summary["eval/total_duration_s"] = total_duration_s

    return EvaluationResult(
        metric_name=metric_name,
        num_trajectory_steps=len(trajectory),
        error_mean=error_mean,
        error_std=error_std,
        error_min=error_min,
        error_max=error_max,
        measurement_frames_per_step=measurement_frames,
        reference_time_ms_mean=ref_time_mean,
        reference_time_ms_min=ref_time_min,
        reference_time_ms_max=ref_time_max,
        inference_time_ms_mean=inf_time_mean,
        inference_time_ms_min=inf_time_min,
        inference_time_ms_max=inf_time_max,
        speedup_ratio=speedup_ratio,
        total_duration_s=total_duration_s,
        correctness_history=correctness_history,
        performance_history=performance_history,
    )
