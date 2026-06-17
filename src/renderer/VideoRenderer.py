"""Video composition and encoding for comparison renders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import imageio.v2 as imageio
import matplotlib.cm as cm
import numpy as np
from PIL import Image

from common.TextureValidation import validate_matching_texture_pair_for_float_ops
from overlay import (
    OverlayStyle,
    compose_comparison_grid,
    draw_label,
    load_overlay_style,
)
from renderer.Renderer import FragmentRenderer


ErrorMode = Literal["absolute", "squared", "flip"]


def _to_rgb_uint8(framebuffer) -> np.ndarray:
    rgb = np.asarray(framebuffer.to_numpy(), dtype=np.float32)[..., :3]
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def _linear_rgb(framebuffer) -> np.ndarray:
    """Render-target RGB clamped to linear [0, 1] (the renderer outputs linear light)."""
    return np.clip(
        np.asarray(framebuffer.to_numpy(), dtype=np.float32)[..., :3], 0.0, 1.0
    )


def _linear_to_display_u8(linear: np.ndarray, *, apply_srgb: bool) -> np.ndarray:
    """Quantize linear-RGB [0, 1] to uint8, optionally applying the sRGB OETF.

    Render targets are linear; the dashboard image preview sRGB-encodes the stored
    EXRs for display, so the video must do the same or frames look too dark. The
    transfer function matches ``dashboard.images._linear_to_srgb``.
    """
    if apply_srgb:
        a = 0.055
        srgb = np.where(
            linear <= 0.0031308,
            12.92 * linear,
            (1 + a) * np.power(linear, 1 / 2.4) - a,
        )
        linear = np.clip(srgb, 0.0, 1.0)
    return (linear * 255.0 + 0.5).astype(np.uint8)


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


# Compare-view error-mode keys → short metric labels burned into the error panel.
_VIDEO_METRIC_LABELS: dict[str, str] = {"abs": "MAE", "sqr": "MSE", "flip": "FLIP"}


class MultiRunComparisonVideoRenderer:
    """Render a labeled 2-row comparison grid as video for N runs at once.

    Mirrors the dashboard image comparison: row 1 = shared reference + each run's
    inference (labeled ``name – X.XX ms``), row 2 = blank + each run's error map
    (labeled ``METRIC value``). Per-frame render durations are supplied by the
    caller (read from each run's ``eval_report.json`` and held across the
    interpolated frames); the error is computed on the fly for ``error_mode``
    (``abs``/``sqr``/``flip``). FLIP uses the GPU metric passed as ``flip_metric``.
    """

    def __init__(
        self,
        *,
        fps: int = 15,
        codec: str = "libx264",
        error_mode: str = "flip",
        error_cmap: str = "magma",
        style: OverlayStyle | None = None,
        flip_metric: object | None = None,
        color_correct: bool = True,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        if error_mode not in _VIDEO_METRIC_LABELS:
            raise ValueError(f"error_mode must be one of {_VIDEO_METRIC_LABELS}")
        self.fps = fps
        self.codec = codec
        self.error_mode = error_mode
        self.error_cmap = error_cmap
        self.style = style or load_overlay_style()
        self.flip_metric = flip_metric
        # sRGB-encode the rendered reference/inference panels so they match the
        # dashboard image preview (render targets are linear → otherwise dark).
        self.color_correct = color_correct

    def _top_label(self, name: str, ms: float | None) -> str:
        if ms is None:
            return name
        return f"{name}{self.style.speedup_sep}{ms:.{self.style.ms_decimals}f} ms"

    def _error_label(self, value: float | None) -> str:
        label = _VIDEO_METRIC_LABELS[self.error_mode]
        if value is None:
            return f"{label} —"
        if self.error_mode == "flip":
            return f"{label} {value:.4f}"
        return f"{label} {value:.3e}"

    def _error_panel(
        self,
        ref_texture: object,
        inf_texture: object,
        reference_linear: np.ndarray,
        inference_linear: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Return (uint8 RGB heatmap, scalar value) for the configured mode.

        Errors are computed in linear light (matching the dashboard image view) and
        colorized with matplotlib magma so the heatmaps look identical to the live
        comparison. For FLIP, the per-pixel scalar comes from the GPU error map's
        alpha channel — not the GPU ``error_map_display`` (which renders darker).
        """
        if self.error_mode == "flip":
            if self.flip_metric is None:
                raise ValueError("flip error_mode requires a flip_metric")
            result = self.flip_metric.compute_with_maps(
                reference_texture=ref_texture, inference_texture=inf_texture
            )
            scalar = self.flip_metric.error_map_to_scalar_numpy(result.error_map)
            heat = _colorize_error_map(scalar, cmap_name=self.error_cmap, vmax=1.0)
            return heat, float(result.mean_flip)

        diff = reference_linear - inference_linear
        if self.error_mode == "abs":
            scalar = np.mean(np.abs(diff), axis=-1)
        else:  # "sqr"
            scalar = np.mean(diff * diff, axis=-1)
        heat = _colorize_error_map(scalar, cmap_name=self.error_cmap)
        return heat, float(scalar.mean())

    def render(
        self,
        *,
        reference_renderer: FragmentRenderer,
        inference_renderers: list[FragmentRenderer],
        trajectory_uniforms: list[dict[str, object]],
        reference_ms: list[float | None],
        inference_ms: list[list[float | None]],
        reference_label: str,
        run_labels: list[str],
        output_path: Path,
    ) -> Path:
        if not trajectory_uniforms:
            raise ValueError("Trajectory is empty, cannot render video")
        if len(inference_renderers) != len(run_labels):
            raise ValueError("inference_renderers and run_labels length mismatch")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(output_path), fps=self.fps, codec=self.codec, macro_block_size=1
        )
        try:
            total = len(trajectory_uniforms)
            for idx, uniforms in enumerate(trajectory_uniforms):
                ref_texture = reference_renderer.render(uniforms)
                reference_linear = _linear_rgb(ref_texture)
                reference_rgb = _linear_to_display_u8(
                    reference_linear, apply_srgb=self.color_correct
                )
                ref_ms = reference_ms[idx] if idx < len(reference_ms) else None
                top_row: list[Image.Image | None] = [
                    draw_label(
                        Image.fromarray(reference_rgb, "RGB"),
                        self._top_label(reference_label, ref_ms),
                        self.style,
                    )
                ]
                err_row: list[Image.Image | None] = [None]

                for j, inf_renderer in enumerate(inference_renderers):
                    inf_texture = inf_renderer.render(uniforms)
                    validate_matching_texture_pair_for_float_ops(
                        reference_texture=ref_texture,
                        inference_texture=inf_texture,
                        owner_name="comparison video",
                    )
                    inference_linear = _linear_rgb(inf_texture)
                    inference_rgb = _linear_to_display_u8(
                        inference_linear, apply_srgb=self.color_correct
                    )
                    ms = inference_ms[j][idx] if idx < len(inference_ms[j]) else None
                    top_row.append(
                        draw_label(
                            Image.fromarray(inference_rgb, "RGB"),
                            self._top_label(run_labels[j], ms),
                            self.style,
                        )
                    )
                    heat, value = self._error_panel(
                        ref_texture, inf_texture, reference_linear, inference_linear
                    )
                    err_row.append(
                        draw_label(
                            Image.fromarray(heat, "RGB"),
                            self._error_label(value),
                            self.style,
                        )
                    )

                grid = compose_comparison_grid([top_row, err_row], self.style)
                writer.append_data(np.asarray(grid))

                if (idx + 1) % max(1, total // 10) == 0 or idx + 1 == total:
                    print(f"[{idx + 1}/{total}] rendered")
        finally:
            writer.close()

        return output_path
