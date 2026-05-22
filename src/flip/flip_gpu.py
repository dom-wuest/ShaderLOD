"""GPU FLIP perceptual error metric.

Thin slangpy wrapper around NVIDIA's FLIP compute shader (LDR path only).
The shader writes:
  - gFLIPErrorMap (rgba32_float): magma-mapped RGB + scalar FLIP in alpha
  - gFLIPErrorMapDisplay (rgba32_float): sRGB-encoded magma RGB for direct display
  - gExposureMapDisplay (rgba32_float): unused in LDR mode but bound for completeness

The scalar mean FLIP is obtained by reducing the alpha channel of the
high-precision error map with ParallelReducer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from common import ParallelReducer
from common.TextureValidation import validate_matching_texture_pair_for_float_ops

FLIP_SHADER_DIR = Path(__file__).parent / "shaders"
# Wrapper file that sets `#define TONE_MAPPER 0` then includes FLIPPass.cs.slang.
# Loading the wrapper instead of the shader directly lets us keep the upstream
# NVIDIA shader unmodified while still satisfying its TONE_MAPPER requirement.
FLIP_SHADER_PATH = FLIP_SHADER_DIR / "FLIPPassLDR.slang"


@dataclass
class _FLIPOutputs:
    """Cached output textures keyed by (width, height)."""

    resolution: tuple[int, int]
    error_map: spy.Texture
    error_map_display: spy.Texture
    exposure_map_display: spy.Texture


@dataclass
class FLIPResult:
    """Bundle of GPU FLIP outputs for one image pair."""

    mean_flip: float
    error_map: spy.Texture
    error_map_display: spy.Texture


class FLIPTextureMetricGPU:
    """GPU FLIP metric.

    Constructor defaults mirror the Falcor pass:
      - LDR mode (gIsHDR = False)
      - magma colormap enabled
      - input clamped to [0, 1]
      - monitor: 3840 px wide, 0.7 m wide, viewed from 0.7 m
    """

    name: str = "flip_gpu"

    def __init__(
        self,
        device: spy.Device,
        *,
        use_magma: bool = True,
        clamp_input: bool = True,
        monitor_width_pixels: int = 3840,
        monitor_width_meters: float = 0.7,
        monitor_distance_meters: float = 0.7,
    ) -> None:
        self.device = device
        self.use_magma = use_magma
        self.clamp_input = clamp_input
        self.monitor_width_pixels = monitor_width_pixels
        self.monitor_width_meters = monitor_width_meters
        self.monitor_distance_meters = monitor_distance_meters

        self.program = device.load_program(
            module_name=FLIP_SHADER_PATH.as_posix(),
            entry_point_names=["main"],
        )
        self.pipeline = device.create_compute_pipeline(program=self.program)

        self.reducer = ParallelReducer(device)
        self._outputs: dict[tuple[int, int], _FLIPOutputs] = {}

    def _ensure_outputs(self, *, width: int, height: int) -> _FLIPOutputs:
        key = (width, height)
        outputs = self._outputs.get(key)
        if outputs is not None:
            return outputs

        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access

        def _make() -> spy.Texture:
            return self.device.create_texture(
                width=width,
                height=height,
                format=spy.Format.rgba32_float,
                usage=usage,
            )

        outputs = _FLIPOutputs(
            resolution=key,
            error_map=_make(),
            error_map_display=_make(),
            exposure_map_display=_make(),
        )
        self._outputs[key] = outputs
        return outputs

    def _bind_and_dispatch(
        self,
        *,
        reference_texture: spy.Texture,
        inference_texture: spy.Texture,
        outputs: _FLIPOutputs,
    ) -> None:
        width, height = outputs.resolution
        command_encoder = self.device.create_command_encoder()

        with command_encoder.begin_compute_pass() as pass_encoder:
            shader_object = pass_encoder.bind_pipeline(self.pipeline)
            cursor = spy.ShaderCursor(shader_object)

            # FLIP convention: gTestImage is the candidate, gReferenceImage is the ground truth.
            cursor["gTestImage"] = inference_texture
            cursor["gReferenceImage"] = reference_texture
            cursor["gFLIPErrorMap"] = outputs.error_map
            cursor["gFLIPErrorMapDisplay"] = outputs.error_map_display
            cursor["gExposureMapDisplay"] = outputs.exposure_map_display

            cb = cursor["PerFrameCB"]
            cb["gResolution"] = spy.uint2(width, height)
            cb["gIsHDR"] = False
            cb["gUseMagma"] = self.use_magma
            cb["gClampInput"] = self.clamp_input

            # HDR-only fields; bound to sane values so the cbuffer is fully initialized.
            cb["gStartExposure"] = 0.0
            cb["gExposureDelta"] = 0.0
            cb["gNumExposures"] = 1

            cb["gMonitorWidthPixels"] = self.monitor_width_pixels
            cb["gMonitorWidthMeters"] = self.monitor_width_meters
            cb["gMonitorDistance"] = self.monitor_distance_meters

            # ComputePassEncoder.dispatch takes TOTAL thread count; slangpy divides
            # by the shader's [numthreads(32, 32, 1)] group size internally.
            pass_encoder.dispatch(thread_count=spy.uint3(width, height, 1))

        self.device.submit_command_buffer(command_encoder.finish())

    def _compute_mean(self, error_map: spy.Texture) -> float:
        # ParallelReducer.reduce_texture_sum returns per-channel sums for rgba32_float.
        # The shader writes the scalar FLIP value into channel 3 (alpha) of the error map.
        sums = self.reducer.reduce_texture_sum(error_map)
        pixel_count = error_map.width * error_map.height
        return float(sums[3]) / float(pixel_count)

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Return mean FLIP error for a reference/inference texture pair."""
        validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="FLIPTextureMetricGPU",
        )
        outputs = self._ensure_outputs(
            width=reference_texture.width, height=reference_texture.height
        )
        self._bind_and_dispatch(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            outputs=outputs,
        )
        return self._compute_mean(outputs.error_map)

    def compute_with_maps(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> FLIPResult:
        """Same as compute(), but also return handles to the GPU error maps.

        The returned textures are owned by this metric instance and reused across calls
        with the same resolution. Callers that need a stable snapshot should copy via
        `.to_numpy()` before invoking the metric again.
        """
        validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="FLIPTextureMetricGPU",
        )
        outputs = self._ensure_outputs(
            width=reference_texture.width, height=reference_texture.height
        )
        self._bind_and_dispatch(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            outputs=outputs,
        )
        mean_flip = self._compute_mean(outputs.error_map)
        return FLIPResult(
            mean_flip=mean_flip,
            error_map=outputs.error_map,
            error_map_display=outputs.error_map_display,
        )

    @staticmethod
    def error_map_to_scalar_numpy(error_map: spy.Texture) -> np.ndarray:
        """Pull the per-pixel scalar FLIP values from the error map alpha channel."""
        data = error_map.to_numpy()
        if data.ndim != 3 or data.shape[-1] != 4:
            raise ValueError(f"Expected HxWx4 error map, got shape {data.shape}")
        return data[..., 3].astype(np.float32)
