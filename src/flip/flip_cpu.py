"""CPU FLIP perceptual error metric backed by NVlabs' flip-evaluator.

flip_evaluator.evaluate() accepts numpy arrays directly (HxWxC, float32, [0,1] for LDR).
We pull pixels from the GPU textures via `.to_numpy()` and forward them.
"""

from __future__ import annotations

from dataclasses import dataclass

import flip_evaluator
import numpy as np
import slangpy as spy

from common.TextureValidation import validate_matching_texture_pair_for_float_ops


# Falcor's FLIPPass defaults: 3840 px wide / 0.7 m wide / 0.7 m viewing distance.
# flip_evaluator's "vc" parameter is [distance_m, width_px, width_m].
_DEFAULT_VC: tuple[float, int, float] = (0.7, 3840, 0.7)


@dataclass
class FLIPCPUResult:
    """Bundle of CPU FLIP outputs for one image pair."""

    mean_flip: float
    error_map: np.ndarray  # HxWx3 magma-colored error map in [0,1]
    parameters: dict


def _texture_to_rgb_float(texture: spy.Texture) -> np.ndarray:
    """Return an HxWx3 float32 array in [0,1] for a 2D float texture."""
    data = texture.to_numpy()
    if data.ndim == 2:
        data = np.repeat(data[..., np.newaxis], 3, axis=-1)
    elif data.ndim == 3:
        if data.shape[-1] >= 3:
            data = data[..., :3]
        else:
            # 1 or 2 channel float texture — broadcast to 3 channels.
            data = np.repeat(data[..., :1], 3, axis=-1)
    else:
        raise ValueError(f"Unsupported texture array shape for FLIP: {data.shape}")
    return np.ascontiguousarray(data, dtype=np.float32)


class FLIPTextureMetric:
    """CPU FLIP metric (LDR mode).

    Wraps flip_evaluator.evaluate(). Inputs are taken to be **linear RGB** in [0,1]
    by default — matching the FragmentRenderer's rgba32_float output. Set
    `inputs_srgb=True` if your textures are sRGB-encoded.
    """

    name: str = "flip"

    def __init__(
        self,
        *,
        inputs_srgb: bool = False,
        apply_magma: bool = True,
        viewing_conditions: tuple[float, int, float] | None = _DEFAULT_VC,
    ) -> None:
        self.inputs_srgb = inputs_srgb
        self.apply_magma = apply_magma
        self.viewing_conditions = viewing_conditions

    def _evaluate(
        self,
        *,
        reference: np.ndarray,
        test: np.ndarray,
    ) -> FLIPCPUResult:
        parameters: dict = {}
        if self.viewing_conditions is not None:
            parameters["vc"] = list(self.viewing_conditions)

        error_map, mean_error, used_params = flip_evaluator.evaluate(
            reference,
            test,
            "LDR",
            inputsRGB=self.inputs_srgb,
            applyMagma=self.apply_magma,
            computeMeanError=True,
            parameters=parameters,
        )
        return FLIPCPUResult(
            mean_flip=float(mean_error),
            error_map=np.asarray(error_map, dtype=np.float32),
            parameters=dict(used_params) if used_params is not None else {},
        )

    def compute(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> float:
        """Return mean FLIP error for a reference/inference texture pair."""
        validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="FLIPTextureMetric",
        )
        reference_np = _texture_to_rgb_float(reference_texture)
        inference_np = _texture_to_rgb_float(inference_texture)

        # flip_evaluator clamps internally for LDR, but our renderer can produce
        # values slightly outside [0,1] from interpolation/noise. Clamp explicitly
        # so it matches the GPU shader's gClampInput=True behavior.
        np.clip(reference_np, 0.0, 1.0, out=reference_np)
        np.clip(inference_np, 0.0, 1.0, out=inference_np)

        return self._evaluate(reference=reference_np, test=inference_np).mean_flip

    def compute_with_map(
        self, *, reference_texture: spy.Texture, inference_texture: spy.Texture
    ) -> FLIPCPUResult:
        """Same as compute(), but also return the error map and parameters dict."""
        validate_matching_texture_pair_for_float_ops(
            reference_texture=reference_texture,
            inference_texture=inference_texture,
            owner_name="FLIPTextureMetric",
        )
        reference_np = _texture_to_rgb_float(reference_texture)
        inference_np = _texture_to_rgb_float(inference_texture)
        np.clip(reference_np, 0.0, 1.0, out=reference_np)
        np.clip(inference_np, 0.0, 1.0, out=inference_np)
        return self._evaluate(reference=reference_np, test=inference_np)
