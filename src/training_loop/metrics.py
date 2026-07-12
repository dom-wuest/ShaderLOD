"""Error metrics for comparing reference and inference textures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeAlias

import numpy as np
import slangpy as spy
from typing_extensions import Protocol

from common import ParallelReducer
from common.TextureValidation import (
    resolve_channel_count,
    validate_matching_texture_pair_for_float_ops,
)

EVALUATION_SHADER_PATH = Path(__file__).parent / "shaders" / "mse.slang"
MRSE_SHADER_PATH = Path(__file__).parent / "shaders" / "mrse.slang"
_SUPPORTED_GPU_CHANNEL_COUNTS = {1, 2, 3, 4}

# Relative-squared-error denominator floor. Mirrors MRSE_EPSILON in mrse.slang;
# keep the two in sync so the CPU and GPU metrics agree numerically.
MRSE_EPSILON = 0.01


class TextureMetric(Protocol):
    """Protocol for scalar texture metrics used by training/evaluation loops."""

    name: str

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Return one scalar error value for a reference/inference texture pair."""
        raise NotImplementedError("TextureMetric must implement compute(...)")


TextureMetricCallable: TypeAlias = Callable[..., float]


@dataclass
class MSETextureMetric:
    """CPU mean squared error metric.

    By default, `channel_count` is derived from the texture format. When `channel_count`
    is provided, it is treated as an upper bound (must be <= format channel count).
    """

    channel_count: int | None = None
    name: str = "mse"

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Compute MSE for a validated reference/inference texture pair on CPU."""
        format_info = validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="MSETextureMetric",
        )
        channel_count = resolve_channel_count(
            format_channel_count=format_info.channel_count,
            configured_channel_count=self.channel_count,
            strict_match=False,
            owner_name="MSETextureMetric",
        )

        reference_np = reference_texture.to_numpy()
        inference_np = inference_texture.to_numpy()

        if reference_np.shape != inference_np.shape:
            raise ValueError(
                "MSETextureMetric numpy shape mismatch after texture validation: "
                f"reference={reference_np.shape}, inference={inference_np.shape}"
            )

        if reference_np.ndim not in (2, 3):
            raise ValueError(
                "MSETextureMetric expects 2D or 3D numpy arrays from textures, got "
                f"{reference_np.ndim} dims"
            )

        if reference_np.ndim == 2:
            reference_view = reference_np[..., np.newaxis]
            inference_view = inference_np[..., np.newaxis]
        else:
            reference_view = reference_np
            inference_view = inference_np

        if channel_count > reference_view.shape[-1]:
            raise ValueError(
                "MSETextureMetric resolved channel count exceeds numpy channel dimension: "
                f"resolved={channel_count}, available={reference_view.shape[-1]}"
            )

        # Keep CPU behavior consistent with the shader variant: for RGBA compare RGB only.
        compared_channels = 3 if channel_count == 4 else channel_count
        diff = reference_view[..., :compared_channels].astype(
            np.float64
        ) - inference_view[..., :compared_channels].astype(np.float64)
        return float(np.mean(diff * diff))


@dataclass
class RMSETextureMetric:
    """CPU root mean squared error metric: ``sqrt`` of :class:`MSETextureMetric`.

    ``channel_count`` follows the same semantics as :class:`MSETextureMetric`
    (derived from the format by default; an upper bound when provided).
    """

    channel_count: int | None = None
    name: str = "rmse"

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Compute RMSE for a validated reference/inference texture pair on CPU."""
        mse = MSETextureMetric(channel_count=self.channel_count).compute(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
        return math.sqrt(mse)


@dataclass
class MRSETextureMetric:
    """CPU mean relative squared error (relMSE) metric.

    Per channel the squared error is normalized by ``reference**2 + epsilon``
    (the reference is the ground truth), then averaged over channels and pixels.
    Mirrors :class:`MSETextureMetric`'s validation and RGBA→RGB rule; the epsilon
    matches ``MRSE_EPSILON`` in ``mrse.slang`` so CPU and GPU agree.
    """

    channel_count: int | None = None
    epsilon: float = MRSE_EPSILON
    name: str = "mrse"

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Compute MRSE for a validated reference/inference texture pair on CPU."""
        format_info = validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="MRSETextureMetric",
        )
        channel_count = resolve_channel_count(
            format_channel_count=format_info.channel_count,
            configured_channel_count=self.channel_count,
            strict_match=False,
            owner_name="MRSETextureMetric",
        )

        reference_np = reference_texture.to_numpy()
        inference_np = inference_texture.to_numpy()

        if reference_np.shape != inference_np.shape:
            raise ValueError(
                "MRSETextureMetric numpy shape mismatch after texture validation: "
                f"reference={reference_np.shape}, inference={inference_np.shape}"
            )

        if reference_np.ndim not in (2, 3):
            raise ValueError(
                "MRSETextureMetric expects 2D or 3D numpy arrays from textures, got "
                f"{reference_np.ndim} dims"
            )

        if reference_np.ndim == 2:
            reference_view = reference_np[..., np.newaxis]
            inference_view = inference_np[..., np.newaxis]
        else:
            reference_view = reference_np
            inference_view = inference_np

        if channel_count > reference_view.shape[-1]:
            raise ValueError(
                "MRSETextureMetric resolved channel count exceeds numpy channel dimension: "
                f"resolved={channel_count}, available={reference_view.shape[-1]}"
            )

        # Keep CPU behavior consistent with the shader variant: for RGBA compare RGB only.
        compared_channels = 3 if channel_count == 4 else channel_count
        reference_cmp = reference_view[..., :compared_channels].astype(np.float64)
        inference_cmp = inference_view[..., :compared_channels].astype(np.float64)
        diff = reference_cmp - inference_cmp
        relative = (diff * diff) / (reference_cmp * reference_cmp + self.epsilon)
        return float(np.mean(relative))


@dataclass
class _MSETextureMetricGPUContext:
    """Cached GPU context for one input channel count."""

    channel_count: int
    squared_error_fn: Any
    error_texture: spy.Texture | None = None
    error_texture_resolution: tuple[int, int] | None = None


class _PerPixelScalarTextureMetricGPU:
    """Base for GPU metrics that reduce a per-pixel scalar error to a mean.

    Subclasses declare a Slang module (``_SHADER_PATH``) exposing per-channel
    entry points named ``{_FUNCTION_BASE_NAME}{1,2,3,4}`` with the signature
    ``(floatN reference, floatN candidate, inout float1 output)``. Each writes a
    scalar error into an ``r32_float`` texture that is summed by a shared
    :class:`ParallelReducer` and divided by the pixel count. Per-channel Slang
    functions and the scratch error texture are cached lazily.
    """

    name: str = "scalar_gpu"
    _SHADER_PATH: Path = EVALUATION_SHADER_PATH
    _FUNCTION_BASE_NAME: str = "MeanSquaredError"

    def __init__(self, device: spy.Device) -> None:
        """Create the metric with reusable module state and one scalar reducer."""
        self.device = device
        try:
            # In Slangpy 0.38.1, loading from file path is more robust than module name lookup.
            self.module = spy.Module.load_from_file(
                device, self._SHADER_PATH.as_posix()
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load evaluation shader module. Ensure device include paths contain "
                "rtxns and training_buffer shader directories."
            ) from exc

        self.reducer = ParallelReducer(device)
        self._contexts: dict[int, _MSETextureMetricGPUContext] = {}
        self._active_channel_count: int | None = None

    def _error_function_name(self, channel_count: int) -> str:
        if channel_count in _SUPPORTED_GPU_CHANNEL_COUNTS:
            return f"{self._FUNCTION_BASE_NAME}{channel_count}"
        raise ValueError(
            f"Unsupported channel_count for GPU {self.name} metric: "
            f"{channel_count}. Supported channel counts are 1, 2, 3, and 4."
        )

    def _create_context(self, channel_count: int) -> _MSETextureMetricGPUContext:
        squared_error_fn = self.module.require_function(
            self._error_function_name(channel_count)
        )
        return _MSETextureMetricGPUContext(
            channel_count=channel_count,
            squared_error_fn=squared_error_fn,
        )

    def _is_active_context_valid(self, channel_count: int) -> bool:
        return (
            self._active_channel_count == channel_count
            and channel_count in self._contexts
        )

    def _get_context(self, channel_count: int) -> _MSETextureMetricGPUContext:
        # Fast path: current channel count matches the active cached context.
        if self._is_active_context_valid(channel_count):
            return self._contexts[channel_count]

        context = self._contexts.get(channel_count)
        if context is None:
            context = self._create_context(channel_count)
            self._contexts[channel_count] = context
        self._active_channel_count = channel_count
        return context

    @staticmethod
    def _is_error_texture_valid(
        context: _MSETextureMetricGPUContext, width: int, height: int
    ) -> bool:
        if context.error_texture is None:
            return False
        if context.error_texture_resolution != (width, height):
            return False
        return context.error_texture.format == spy.Format.r32_float

    def _ensure_error_texture(
        self, *, context: _MSETextureMetricGPUContext, width: int, height: int
    ) -> spy.Texture:
        if self._is_error_texture_valid(context, width, height):
            assert context.error_texture is not None
            return context.error_texture

        context.error_texture = self.device.create_texture(
            width=width,
            height=height,
            format=spy.Format.r32_float,
            usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
        )
        context.error_texture_resolution = (width, height)
        return context.error_texture

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Compute the metric for a validated reference/inference pair on GPU."""
        format_info = validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name=type(self).__name__,
        )
        channel_count = format_info.channel_count

        context = self._get_context(channel_count)
        error_texture = self._ensure_error_texture(
            context=context,
            width=reference_texture.width,
            height=reference_texture.height,
        )

        context.squared_error_fn(reference_texture, inference_texture, error_texture)
        total_error = float(self.reducer.reduce_texture_sum(error_texture)[0])
        pixel_count = reference_texture.width * reference_texture.height
        return total_error / float(pixel_count)


class MSETextureMetricGPU(_PerPixelScalarTextureMetricGPU):
    """GPU mean squared error metric with lazy per-channel context caching."""

    name: str = "mse_gpu"
    _SHADER_PATH: Path = EVALUATION_SHADER_PATH
    _FUNCTION_BASE_NAME: str = "MeanSquaredError"


class MRSETextureMetricGPU(_PerPixelScalarTextureMetricGPU):
    """GPU mean relative squared error (relMSE) metric.

    Identical machinery to :class:`MSETextureMetricGPU`; only the shader module
    and entry-point name differ. The relative denominator and epsilon live in
    ``mrse.slang`` (``MRSE_EPSILON``), kept in sync with :data:`MRSE_EPSILON`.
    """

    name: str = "mrse_gpu"
    _SHADER_PATH: Path = MRSE_SHADER_PATH
    _FUNCTION_BASE_NAME: str = "RelativeSquaredError"


class RMSETextureMetricGPU:
    """GPU root mean squared error metric: ``sqrt`` of :class:`MSETextureMetricGPU`.

    Wraps an MSE metric instance so it inherits the per-channel context caching
    and validation, taking the square root of the reduced mean.
    """

    name: str = "rmse_gpu"

    def __init__(self, device: spy.Device) -> None:
        """Create the metric backed by a reusable GPU MSE metric."""
        self._mse = MSETextureMetricGPU(device)

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Compute RMSE for a validated reference/inference texture pair on GPU."""
        mse = self._mse.compute(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
        )
        return math.sqrt(mse)
