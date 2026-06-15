"""Video composition and encoding for comparison renders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import imageio.v2 as imageio
import matplotlib.cm as cm
import numpy as np

from common.TextureValidation import validate_matching_texture_pair_for_float_ops
from renderer.Renderer import FragmentRenderer


ErrorMode = Literal["absolute", "squared", "flip"]


def _to_rgb_uint8(framebuffer) -> np.ndarray:
    rgb = np.asarray(framebuffer.to_numpy(), dtype=np.float32)[..., :3]
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def _flip_error_map(reference_rgb: np.ndarray, inference_rgb: np.ndarray) -> np.ndarray:
    """Per-pixel FLIP error map for two linear-RGB uint8 frames.

    Mirrors the dashboard image panel (``dashboard.images._compute_error_scalar``):
    frames are linear light in [0, 1] after dividing by 255, so ``inputsRGB=False``.
    """
    import flip_evaluator

    ref = np.ascontiguousarray(reference_rgb.astype(np.float32) / 255.0)
    inf = np.ascontiguousarray(inference_rgb.astype(np.float32) / 255.0)
    scalar_map, _mean, _params = flip_evaluator.evaluate(
        ref,
        inf,
        "LDR",
        inputsRGB=False,
        applyMagma=False,
        computeMeanError=False,
    )
    scalar_map = np.asarray(scalar_map, dtype=np.float32)
    if scalar_map.ndim == 3 and scalar_map.shape[-1] == 1:
        scalar_map = scalar_map[..., 0]
    elif scalar_map.ndim == 3:
        scalar_map = scalar_map.mean(axis=-1)
    return scalar_map


def _colorize_error_map(
    error_map: np.ndarray, *, cmap_name: str, vmax: float | None = None
) -> np.ndarray:
    error_map = np.asarray(error_map, dtype=np.float32)
    if error_map.ndim != 2:
        raise ValueError(f"Expected a 2D scalar error map, got shape {error_map.shape}")

    if vmax is not None:
        # Fixed display range (e.g. FLIP is a perceptual scalar already in [0, 1]).
        max_value = float(vmax)
    else:
        finite = np.isfinite(error_map)
        max_value = float(np.max(error_map[finite])) if finite.any() else 0.0

    if max_value <= 0.0:
        normalized = np.zeros_like(error_map, dtype=np.float32)
    else:
        normalized = np.clip(error_map / max_value, 0.0, 1.0)

    rgba = cm.get_cmap(cmap_name)(normalized)
    return (np.clip(rgba[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)


class ComparisonTransform(Protocol):
    label: str

    def render(
        self, reference_rgb: np.ndarray, inference_rgb: np.ndarray
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class ReferenceTransform:
    label: str = "reference"

    def render(
        self, reference_rgb: np.ndarray, inference_rgb: np.ndarray
    ) -> np.ndarray:
        return reference_rgb


@dataclass(frozen=True)
class InferenceTransform:
    label: str = "inference"

    def render(
        self, reference_rgb: np.ndarray, inference_rgb: np.ndarray
    ) -> np.ndarray:
        return inference_rgb


@dataclass(frozen=True)
class ErrorTransform:
    label: str = "squared error"
    mode: ErrorMode = "squared"
    cmap_name: str = "magma"

    def render(
        self, reference_rgb: np.ndarray, inference_rgb: np.ndarray
    ) -> np.ndarray:
        if self.mode == "flip":
            # FLIP is already a perceptual scalar in [0, 1]; use that range verbatim
            # so magnitudes stay comparable across frames and runs.
            error_map = _flip_error_map(reference_rgb, inference_rgb)
            return _colorize_error_map(error_map, cmap_name=self.cmap_name, vmax=1.0)
        diff = reference_rgb.astype(np.float32) - inference_rgb.astype(np.float32)
        if self.mode == "absolute":
            error_map = np.mean(np.abs(diff), axis=-1)
        elif self.mode == "squared":
            error_map = np.mean(diff * diff, axis=-1)
        else:
            raise ValueError(f"Unsupported error mode: {self.mode}")
        return _colorize_error_map(error_map, cmap_name=self.cmap_name)


@dataclass(frozen=True)
class PanelSpec:
    title: str
    transform: ComparisonTransform


def _compose_panels(panels: list[np.ndarray]) -> np.ndarray:
    if not panels:
        raise ValueError("No panels provided for video composition")
    heights = {panel.shape[0] for panel in panels}
    if len(heights) != 1:
        raise ValueError("All panels must have the same height")
    return np.concatenate(panels, axis=1)


class ComparisonVideoRenderer:
    def __init__(
        self,
        *,
        fps: int = 15,
        codec: str = "libx264",
        error_mode: ErrorMode = "squared",
        error_cmap: str = "magma",
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.fps = fps
        self.codec = codec
        self.panels = [
            PanelSpec(title="reference", transform=ReferenceTransform()),
            PanelSpec(title="inference", transform=InferenceTransform()),
            PanelSpec(
                title=f"{error_mode} error",
                transform=ErrorTransform(mode=error_mode, cmap_name=error_cmap),
            ),
        ]

    def render_trajectory_video(
        self,
        *,
        reference_renderer: FragmentRenderer,
        inference_renderer: FragmentRenderer,
        trajectory_uniforms: list[dict[str, object]],
        output_path: Path,
    ) -> Path:
        if not trajectory_uniforms:
            raise ValueError("Trajectory is empty, cannot render video")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = imageio.get_writer(
            str(output_path),
            fps=self.fps,
            codec=self.codec,
            macro_block_size=1,
        )
        try:
            total = len(trajectory_uniforms)
            for idx, uniforms in enumerate(trajectory_uniforms):
                ref_texture = reference_renderer.render(uniforms)
                inf_texture = inference_renderer.render(uniforms)
                validate_matching_texture_pair_for_float_ops(
                    reference_texture=ref_texture,
                    inference_texture=inf_texture,
                    owner_name="comparison video",
                )

                reference_rgb = _to_rgb_uint8(ref_texture)
                inference_rgb = _to_rgb_uint8(inf_texture)
                panel_frames = [
                    panel.transform.render(reference_rgb, inference_rgb)
                    for panel in self.panels
                ]
                frame = _compose_panels(panel_frames)
                writer.append_data(frame)

                if (idx + 1) % max(1, total // 10) == 0 or idx + 1 == total:
                    print(f"[{idx + 1}/{total}] rendered")
        finally:
            writer.close()

        return output_path
