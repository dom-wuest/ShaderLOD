from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, TypeAlias, cast

import numpy as np
import slangpy as spy
import wandb

from renderer.Renderer import FragmentRenderer
from .sampling import (
    UniformSamplingCallable,
    UniformSamplingStrategy,
    sample_uniforms,
)


class TextureMetric(Protocol):
    name: str

    def compute(
        self,
        *,
        reference_texture: spy.Texture,
        inference_texture: spy.Texture,
        device: spy.Device,
    ) -> float:
        """Return one scalar error value for a reference/inference texture pair."""
        raise NotImplementedError("TextureMetric must implement compute(...)")


TextureMetricCallable: TypeAlias = Callable[..., float]


@dataclass
class MSETextureMetric:
    """Mean squared error over the first N channels (RGB by default)."""

    channel_count: int = 3
    name: str = "mse"

    def compute(
        self,
        *,
        reference_texture: spy.Texture,
        inference_texture: spy.Texture,
        device: spy.Device,
    ) -> float:
        if self.channel_count <= 0:
            raise ValueError("channel_count must be > 0")

        reference_np = reference_texture.to_numpy()
        inference_np = inference_texture.to_numpy()

        if reference_np.shape != inference_np.shape:
            raise ValueError(
                "Metric input shape mismatch: "
                f"reference={reference_np.shape}, inference={inference_np.shape}"
            )

        if reference_np.ndim < 3:
            raise ValueError(
                f"Expected texture arrays with >= 3 dims, got {reference_np.ndim}"
            )

        available_channels = reference_np.shape[-1]
        if self.channel_count > available_channels:
            raise ValueError(
                "channel_count exceeds available texture channels: "
                f"requested={self.channel_count}, available={available_channels}"
            )

        diff = reference_np[..., : self.channel_count].astype(
            np.float64
        ) - inference_np[..., : self.channel_count].astype(np.float64)
        return float(np.mean(diff * diff))


@dataclass
class EvaluationResult:
    metric_name: str
    num_frames: int
    total_duration_s: float
    error_mean: float
    error_std: float
    error_min: float
    error_max: float
    reference_render_time_ms_mean: float
    inference_render_time_ms_mean: float
    reference_wall_time_ms_mean: float
    inference_wall_time_ms_mean: float
    reference_gpu_time_ms_mean: float | None
    inference_gpu_time_ms_mean: float | None
    speedup_ratio_mean: float
    history: list[dict[str, Any]]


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
        metric_name_str = str(metric_name).strip()
        if metric_name_str:
            return metric_name_str

    fn_name = getattr(metric, "__name__", None)
    if fn_name is not None:
        fn_name_str = str(fn_name).strip()
        if fn_name_str:
            return fn_name_str

    return type(metric).__name__


def _compute_metric(
    metric: TextureMetric | TextureMetricCallable,
    *,
    reference_texture: spy.Texture,
    inference_texture: spy.Texture,
    device: spy.Device,
) -> float:
    if hasattr(metric, "compute"):
        value = metric.compute(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            device=device,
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
                device=device,
            )
        except TypeError:
            value = metric_fn(reference_texture, inference_texture)

    return float(value)


def _render_with_timing(
    *, renderer: FragmentRenderer, uniforms: dict[str, Any], device: spy.Device
) -> tuple[spy.Texture, float, float, float | None]:
    start = time.perf_counter()
    texture = renderer.render(uniforms)
    device.wait()
    wall_time_ms = (time.perf_counter() - start) * 1000.0

    gpu_time_ms = renderer.get_last_render_duration_ms()
    selected_time_ms = gpu_time_ms if gpu_time_ms is not None else wall_time_ms

    return texture, selected_time_ms, wall_time_ms, gpu_time_ms


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64)))


def _mean_optional(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return _mean(present)


def evaluate_renderer_pair(
    *,
    reference_renderer: FragmentRenderer,
    inference_renderer: FragmentRenderer,
    metric: TextureMetric | TextureMetricCallable,
    uniform_sampling_strategy: UniformSamplingStrategy | UniformSamplingCallable,
    num_frames: int,
    run: wandb.Run,
    device: spy.Device,
) -> EvaluationResult:
    if num_frames <= 0:
        raise ValueError("num_frames must be > 0")

    metric_name = _resolve_metric_name(metric)

    run.define_metric("eval/frame")
    run.define_metric("eval/*", step_metric="eval/frame")

    start = time.perf_counter()

    errors: list[float] = []
    reference_times_ms: list[float] = []
    inference_times_ms: list[float] = []
    reference_wall_times_ms: list[float] = []
    inference_wall_times_ms: list[float] = []
    reference_gpu_times_ms: list[float | None] = []
    inference_gpu_times_ms: list[float | None] = []
    history: list[dict[str, Any]] = []

    for frame_idx in range(num_frames):
        uniforms = sample_uniforms(
            uniform_sampling_strategy,
            phase="evaluation",
            epoch=0,
            render_index=frame_idx,
        )
        print(
            f"Evaluating frame {frame_idx + 1}/{num_frames} with uniforms: {uniforms}"
        )

        (
            reference_texture,
            reference_time_ms,
            reference_wall_time_ms,
            reference_gpu_time_ms,
        ) = _render_with_timing(
            renderer=reference_renderer,
            uniforms=uniforms,
            device=device,
        )

        (
            inference_texture,
            inference_time_ms,
            inference_wall_time_ms,
            inference_gpu_time_ms,
        ) = _render_with_timing(
            renderer=inference_renderer,
            uniforms=uniforms,
            device=device,
        )

        print(
            f"Frame {frame_idx + 1}: "
            f"reference_time={reference_time_ms:.4f}ms, "
            f"inference_time={inference_time_ms:.4f}ms, "
            f"reference_wall_time={reference_wall_time_ms:.4f}ms, "
            f"inference_wall_time={inference_wall_time_ms:.4f}ms, "
            f"reference_gpu_time={reference_gpu_time_ms:.4f}ms, "
            f"inference_gpu_time={inference_gpu_time_ms:.4f}ms"
        )
        error = _compute_metric(
            metric,
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            device=device,
        )

        speedup_ratio = (
            reference_time_ms / inference_time_ms
            if inference_time_ms > 0.0
            else float("inf")
        )

        frame_log = {
            "eval/frame": frame_idx + 1,
            "eval/metric_name": metric_name,
            "eval/error": error,
            "eval/reference/render_time_ms": reference_time_ms,
            "eval/inference/render_time_ms": inference_time_ms,
            "eval/reference/render_wall_time_ms": reference_wall_time_ms,
            "eval/inference/render_wall_time_ms": inference_wall_time_ms,
            "eval/speedup_ratio": speedup_ratio,
            "eval/uniforms": _to_json_safe(uniforms),
        }
        if reference_gpu_time_ms is not None:
            frame_log["eval/reference/render_gpu_time_ms"] = reference_gpu_time_ms
        if inference_gpu_time_ms is not None:
            frame_log["eval/inference/render_gpu_time_ms"] = inference_gpu_time_ms

        run.log(frame_log)

        errors.append(error)
        reference_times_ms.append(reference_time_ms)
        inference_times_ms.append(inference_time_ms)
        reference_wall_times_ms.append(reference_wall_time_ms)
        inference_wall_times_ms.append(inference_wall_time_ms)
        reference_gpu_times_ms.append(reference_gpu_time_ms)
        inference_gpu_times_ms.append(inference_gpu_time_ms)
        history.append(frame_log)

    total_duration_s = time.perf_counter() - start

    error_mean = _mean(errors)
    error_std = _std(errors)
    error_min = float(np.min(np.asarray(errors, dtype=np.float64)))
    error_max = float(np.max(np.asarray(errors, dtype=np.float64)))

    reference_render_time_ms_mean = _mean(reference_times_ms)
    inference_render_time_ms_mean = _mean(inference_times_ms)
    speedup_ratio_mean = (
        reference_render_time_ms_mean / inference_render_time_ms_mean
        if inference_render_time_ms_mean > 0.0
        else float("inf")
    )

    reference_wall_time_ms_mean = _mean(reference_wall_times_ms)
    inference_wall_time_ms_mean = _mean(inference_wall_times_ms)

    reference_gpu_time_ms_mean = _mean_optional(reference_gpu_times_ms)
    inference_gpu_time_ms_mean = _mean_optional(inference_gpu_times_ms)

    run.summary["eval/metric_name"] = metric_name
    run.summary["eval/num_frames"] = num_frames
    run.summary["eval/error_mean"] = error_mean
    run.summary["eval/error_std"] = error_std
    run.summary["eval/error_min"] = error_min
    run.summary["eval/error_max"] = error_max
    run.summary["eval/reference/render_time_ms_mean"] = reference_render_time_ms_mean
    run.summary["eval/inference/render_time_ms_mean"] = inference_render_time_ms_mean
    run.summary["eval/reference/render_wall_time_ms_mean"] = reference_wall_time_ms_mean
    run.summary["eval/inference/render_wall_time_ms_mean"] = inference_wall_time_ms_mean
    run.summary["eval/speedup_ratio_mean"] = speedup_ratio_mean
    run.summary["eval/total_duration_s"] = total_duration_s
    if reference_gpu_time_ms_mean is not None:
        run.summary["eval/reference/render_gpu_time_ms_mean"] = (
            reference_gpu_time_ms_mean
        )
    if inference_gpu_time_ms_mean is not None:
        run.summary["eval/inference/render_gpu_time_ms_mean"] = (
            inference_gpu_time_ms_mean
        )

    return EvaluationResult(
        metric_name=metric_name,
        num_frames=num_frames,
        total_duration_s=total_duration_s,
        error_mean=error_mean,
        error_std=error_std,
        error_min=error_min,
        error_max=error_max,
        reference_render_time_ms_mean=reference_render_time_ms_mean,
        inference_render_time_ms_mean=inference_render_time_ms_mean,
        reference_wall_time_ms_mean=reference_wall_time_ms_mean,
        inference_wall_time_ms_mean=inference_wall_time_ms_mean,
        reference_gpu_time_ms_mean=reference_gpu_time_ms_mean,
        inference_gpu_time_ms_mean=inference_gpu_time_ms_mean,
        speedup_ratio_mean=speedup_ratio_mean,
        history=history,
    )
