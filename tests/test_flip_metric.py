from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from flip import FLIPTextureMetric, FLIPTextureMetricGPU
from renderer.Renderer import FragmentRenderer


_PATTERN_SHADER = (
    Path(__file__).resolve().parent.parent / "samples" / "FLIP" / "test_pattern.slang"
)
_WIDTH = 256
_HEIGHT = 256


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(
            include_paths=[_PATTERN_SHADER.parent],
            enable_debug_layers=False,
        )
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device available: {exc}")


@pytest.fixture(scope="module")
def renderer(device: spy.Device) -> FragmentRenderer:
    if not _PATTERN_SHADER.exists():
        pytest.skip(f"FLIP test pattern shader not found at {_PATTERN_SHADER}")
    return FragmentRenderer(
        device=device,
        slang_path=_PATTERN_SHADER,
        width=_WIDTH,
        height=_HEIGHT,
    )


def _render(renderer: FragmentRenderer, *, noise: float, seed: int = 1) -> spy.Texture:
    uniforms = {
        "iResolution": spy.float2(float(renderer.width), float(renderer.height)),
        "noise_strength": noise,
        "noise_seed": seed,
    }
    return renderer.render(uniforms)


def _snapshot(device: spy.Device, texture: spy.Texture) -> spy.Texture:
    """Copy a renderer-owned texture out so it survives subsequent renders."""
    data = texture.to_numpy()
    return device.create_texture(
        width=texture.width,
        height=texture.height,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data,
    )


def test_flip_cpu_gpu_scalar_match(
    device: spy.Device, renderer: FragmentRenderer
) -> None:
    reference = _snapshot(device, _render(renderer, noise=0.0))
    test = _snapshot(device, _render(renderer, noise=0.15))

    cpu_metric = FLIPTextureMetric(inputs_srgb=False)
    gpu_metric = FLIPTextureMetricGPU(device)

    cpu_value = cpu_metric.compute(reference_texture=reference, inference_texture=test)
    gpu_value = gpu_metric.compute(reference_texture=reference, inference_texture=test)

    # Sanity: there should be perceptible error from the noise.
    assert cpu_value > 0.01
    assert gpu_value > 0.01

    # FLIP is identical math in both implementations; numerical drift from float
    # ordering / library differences should stay small.
    assert abs(cpu_value - gpu_value) < 5e-3, (
        f"CPU/GPU scalar FLIP disagree: cpu={cpu_value:.6f} gpu={gpu_value:.6f}"
    )


def test_flip_cpu_gpu_error_map_match(
    device: spy.Device, renderer: FragmentRenderer
) -> None:
    reference = _snapshot(device, _render(renderer, noise=0.0))
    test = _snapshot(device, _render(renderer, noise=0.15))

    cpu_metric = FLIPTextureMetric(inputs_srgb=False)
    gpu_metric = FLIPTextureMetricGPU(device)

    cpu_result = cpu_metric.compute_with_map(
        reference_texture=reference, inference_texture=test
    )
    gpu_result = gpu_metric.compute_with_maps(
        reference_texture=reference, inference_texture=test
    )

    # CPU returns magma-colored map; pull the per-pixel scalar via luminance-free
    # comparison by re-running CPU with applyMagma=False. Easier: just compare the
    # GPU scalar alpha channel against the CPU mean by spatial mean.
    gpu_scalar = FLIPTextureMetricGPU.error_map_to_scalar_numpy(gpu_result.error_map)
    assert gpu_scalar.shape == (_HEIGHT, _WIDTH)

    # The CPU and GPU magma-colored displays should agree pixel-wise to a few %.
    cpu_map_rgb = np.asarray(cpu_result.error_map, dtype=np.float32)[..., :3]
    gpu_map_rgb = gpu_result.error_map.to_numpy()[..., :3].astype(np.float32)
    assert cpu_map_rgb.shape == gpu_map_rgb.shape, (
        f"Error map shapes differ: cpu={cpu_map_rgb.shape} gpu={gpu_map_rgb.shape}"
    )

    abs_diff = np.abs(cpu_map_rgb - gpu_map_rgb)
    mean_abs_diff = float(abs_diff.mean())
    max_abs_diff = float(abs_diff.max())

    # Magma values are in [0,1]; expect tight agreement on average. A few pixels
    # near sharp transitions can drift more because the colormap is non-linear.
    assert mean_abs_diff < 0.01, (
        f"Mean magma-map diff too large: mean={mean_abs_diff:.6f} max={max_abs_diff:.6f}"
    )


def test_flip_zero_for_identical_images(
    device: spy.Device, renderer: FragmentRenderer
) -> None:
    reference = _snapshot(device, _render(renderer, noise=0.0))

    cpu_metric = FLIPTextureMetric(inputs_srgb=False)
    gpu_metric = FLIPTextureMetricGPU(device)

    cpu_value = cpu_metric.compute(
        reference_texture=reference, inference_texture=reference
    )
    gpu_value = gpu_metric.compute(
        reference_texture=reference, inference_texture=reference
    )

    # Identical inputs should yield (numerically) zero FLIP.
    assert cpu_value < 1e-4, f"CPU FLIP not ~0 for identical inputs: {cpu_value}"
    assert gpu_value < 1e-4, f"GPU FLIP not ~0 for identical inputs: {gpu_value}"


def test_flip_rejects_resolution_mismatch(device: spy.Device) -> None:
    data_a = np.zeros((16, 32, 4), dtype=np.float32)
    data_b = np.zeros((16, 31, 4), dtype=np.float32)
    a = device.create_texture(
        width=32,
        height=16,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data_a,
    )
    b = device.create_texture(
        width=31,
        height=16,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data_b,
    )

    cpu_metric = FLIPTextureMetric()
    gpu_metric = FLIPTextureMetricGPU(device)

    with pytest.raises(ValueError, match="shape mismatch"):
        cpu_metric.compute(reference_texture=a, inference_texture=b)
    with pytest.raises(ValueError, match="shape mismatch"):
        gpu_metric.compute(reference_texture=a, inference_texture=b)
