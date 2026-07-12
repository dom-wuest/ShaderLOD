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
class ReferencePerformance:
    """Once-per-run reference timing, reused by every candidate evaluation.

    Stored per-step so per-trial reports and W&B plots keep their per-step
    reference series. Only valid for the exact (retargeted) trajectory and
    evaluation resolution it was measured at — consumers must validate
    ``num_trajectory_steps`` / ``resolution`` before reuse.
    """

    num_trajectory_steps: int
    resolution: tuple[int, int]  # (width, height) of the evaluation framebuffer
    startup_frames: int
    warmup_per_step: int
    measurement_frames: int
    # Per-step timing stats: {"mean_ms", "min_ms", "max_ms", "std_ms"} each.
    steps: list[dict[str, float]]
    # Aggregates over the per-step means.
    time_ms_mean: float
    time_ms_min: float
    time_ms_max: float
    total_duration_s: float

    @classmethod
    def from_step_perfs(
        cls,
        step_perfs: list[_StepPerf],
        *,
        resolution: tuple[int, int],
        startup_frames: int,
        warmup_per_step: int,
        measurement_frames: int,
        total_duration_s: float,
    ) -> "ReferencePerformance":
        means = np.asarray([p.mean_ms for p in step_perfs], dtype=np.float64)
        return cls(
            num_trajectory_steps=len(step_perfs),
            resolution=(int(resolution[0]), int(resolution[1])),
            startup_frames=startup_frames,
            warmup_per_step=warmup_per_step,
            measurement_frames=measurement_frames,
            steps=[
                {
                    "mean_ms": p.mean_ms,
                    "min_ms": p.min_ms,
                    "max_ms": p.max_ms,
                    "std_ms": p.std_ms,
                }
                for p in step_perfs
            ],
            time_ms_mean=float(np.mean(means)),
            time_ms_min=float(np.min(means)),
            time_ms_max=float(np.max(means)),
            total_duration_s=total_duration_s,
        )

    def step_perfs(self) -> list[_StepPerf]:
        return [
            _StepPerf(
                mean_ms=float(s["mean_ms"]),
                min_ms=float(s["min_ms"]),
                max_ms=float(s["max_ms"]),
                std_ms=float(s["std_ms"]),
            )
            for s in self.steps
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_trajectory_steps": self.num_trajectory_steps,
            "resolution": list(self.resolution),
            "startup_frames": self.startup_frames,
            "warmup_per_step": self.warmup_per_step,
            "measurement_frames": self.measurement_frames,
            "time_ms_mean": self.time_ms_mean,
            "time_ms_min": self.time_ms_min,
            "time_ms_max": self.time_ms_max,
            "total_duration_s": self.total_duration_s,
            "steps": self.steps,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReferencePerformance":
        res = d["resolution"]
        return cls(
            num_trajectory_steps=int(d["num_trajectory_steps"]),
            resolution=(int(res[0]), int(res[1])),
            startup_frames=int(d["startup_frames"]),
            warmup_per_step=int(d["warmup_per_step"]),
            measurement_frames=int(d["measurement_frames"]),
            steps=[{k: float(v) for k, v in s.items()} for s in d["steps"]],
            time_ms_mean=float(d["time_ms_mean"]),
            time_ms_min=float(d["time_ms_min"]),
            time_ms_max=float(d["time_ms_max"]),
            total_duration_s=float(d["total_duration_s"]),
        )


@dataclass
class EvaluationResult:
    metric_name: str
    num_trajectory_steps: int
    # Correctness — trajectory-level aggregates of per-step error scalar.
    # The metric type is configured (mse/rmse/mrse/flip, gpu or cpu variant); the
    # name is generic so this dataclass works regardless of which one is active.
    error_mean: float
    error_std: float
    error_min: float
    error_max: float
    # Performance — trajectory-level aggregates of per-step timing means
    measurement_frames_per_step: int
    startup_frames: int
    # "precomputed" when reference times came from a shared once-per-run
    # measurement; "measured" when this evaluation timed the reference itself.
    reference_time_source: str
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


def measure_renderer_performance(
    *,
    renderer: FragmentRenderer,
    trajectory: EvaluationTrajectory,
    startup_frames: int,
    warmup_per_step: int,
    measurement_frames: int,
    device: spy.Device,
) -> list[_StepPerf]:
    """Time one renderer along the trajectory.

    Renders ``startup_frames`` discarded frames with the first step's uniforms
    (ramps up GPU clocks once), then per step: ``warmup_per_step`` discarded
    renders followed by ``measurement_frames`` timed renders.
    """
    if len(trajectory) == 0:
        raise ValueError("trajectory must contain at least one frame")

    first_uniforms = trajectory.uniforms[0]
    for _ in range(startup_frames):
        renderer.render(first_uniforms)
        device.wait()

    step_perfs: list[_StepPerf] = []
    for uniforms in trajectory.uniforms:
        for _ in range(warmup_per_step):
            renderer.render(uniforms)
            device.wait()
        times = _measure_renderer_step(
            renderer=renderer,
            uniforms=uniforms,
            device=device,
            measurement_frames=measurement_frames,
        )
        step_perfs.append(_step_perf(times))
    return step_perfs


def _evaluate_performance(
    *,
    reference_renderer: FragmentRenderer,
    inference_renderer: FragmentRenderer,
    trajectory: EvaluationTrajectory,
    startup_frames: int,
    warmup_per_step: int,
    measurement_frames: int,
    reference_performance: ReferencePerformance | None,
    run: wandb.Run,
    device: spy.Device,
) -> tuple[list[_StepPerf], list[_StepPerf], list[dict[str, Any]]]:
    """Time the inference renderer; reference times come from the precomputed
    ``reference_performance`` when given, else from a fresh measurement.

    Returns ``(ref_step_perfs, inf_step_perfs, history)``. The per-step W&B
    log keeps the ``perf/reference/*`` series in both cases so dashboards stay
    uniform (precomputed values are replayed).
    """
    run.define_metric("perf/step")
    run.define_metric("perf/*", step_metric="perf/step")

    if reference_performance is not None:
        ref_step_perfs = reference_performance.step_perfs()
    else:
        ref_step_perfs = measure_renderer_performance(
            renderer=reference_renderer,
            trajectory=trajectory,
            startup_frames=startup_frames,
            warmup_per_step=warmup_per_step,
            measurement_frames=measurement_frames,
            device=device,
        )

    inf_step_perfs = measure_renderer_performance(
        renderer=inference_renderer,
        trajectory=trajectory,
        startup_frames=startup_frames,
        warmup_per_step=warmup_per_step,
        measurement_frames=measurement_frames,
        device=device,
    )

    history: list[dict[str, Any]] = []
    for step_idx, (ref_perf, inf_perf) in enumerate(
        zip(ref_step_perfs, inf_step_perfs)
    ):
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
    startup_frames: int = 0,
    reference_performance: ReferencePerformance | None = None,
) -> EvaluationResult:
    if len(trajectory) == 0:
        raise ValueError("trajectory must contain at least one frame")
    if reference_performance is not None and (
        reference_performance.num_trajectory_steps != len(trajectory)
    ):
        raise ValueError(
            "precomputed reference performance covers "
            f"{reference_performance.num_trajectory_steps} step(s) but the "
            f"trajectory has {len(trajectory)}"
        )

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
        startup_frames=startup_frames,
        warmup_per_step=warmup_per_step,
        measurement_frames=measurement_frames,
        reference_performance=reference_performance,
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
        startup_frames=startup_frames,
        reference_time_source=(
            "precomputed" if reference_performance is not None else "measured"
        ),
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
