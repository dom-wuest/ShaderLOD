"""FLIP demo.

Renders a clean reference image and a noisy test image with the same shader,
runs both the CPU (NVlabs flip-evaluator) and GPU (slangpy compute shader)
FLIP metrics, and saves the error maps + reference/test images to disk.
"""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import slangpy as spy

from common import create_spy_device, save_framebuffer_to_image
from flip import FLIPTextureMetric, FLIPTextureMetricGPU
from renderer.Renderer import FragmentRenderer


WIDTH = 512
HEIGHT = 512


def _render(renderer: FragmentRenderer, *, noise_strength: float) -> spy.Texture:
    uniforms = {
        "iResolution": spy.float2(float(renderer.width), float(renderer.height)),
        "noise_strength": noise_strength,
        "noise_seed": 1,
    }
    return renderer.render(uniforms)


def _save_error_map_png(error_map: np.ndarray, path: Path) -> None:
    """Save an HxWx3 float error map (in [0,1]) as an 8-bit PNG."""
    rgb = np.clip(error_map[..., :3], 0.0, 1.0)
    iio.imwrite(path, (rgb * 255.0 + 0.5).astype(np.uint8))


def main() -> None:
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "test_pattern.slang"
    output_dir = sample_dir / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(include_paths=[sample_dir])

    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=WIDTH,
        height=HEIGHT,
    )

    # Render reference and a noisy variant.
    reference = _render(renderer, noise_strength=0.0)
    save_framebuffer_to_image(reference, output_dir / "reference.png")

    # Render test image into a separate texture by snapshotting first.
    # FragmentRenderer reuses its render target, so we copy the reference out
    # before re-rendering. Easiest snapshot: create a new texture from numpy.
    reference_np = reference.to_numpy()
    reference_snapshot = device.create_texture(
        width=WIDTH,
        height=HEIGHT,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=reference_np,
    )

    test = _render(renderer, noise_strength=0.15)
    save_framebuffer_to_image(test, output_dir / "test.png")

    # CPU FLIP.
    cpu_metric = FLIPTextureMetric(inputs_srgb=False)
    cpu_result = cpu_metric.compute_with_map(
        reference_texture=reference_snapshot, inference_texture=test
    )
    print(f"[CPU] mean FLIP = {cpu_result.mean_flip:.6f}")
    print(f"[CPU] parameters used: {cpu_result.parameters}")
    _save_error_map_png(cpu_result.error_map, output_dir / "flip_cpu.png")

    # GPU FLIP.
    gpu_metric = FLIPTextureMetricGPU(device)
    gpu_result = gpu_metric.compute_with_maps(
        reference_texture=reference_snapshot, inference_texture=test
    )
    print(f"[GPU] mean FLIP = {gpu_result.mean_flip:.6f}")
    save_framebuffer_to_image(gpu_result.error_map_display, output_dir / "flip_gpu.png")

    print(
        f"[diff] |CPU - GPU| = {abs(cpu_result.mean_flip - gpu_result.mean_flip):.6f}"
    )
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
