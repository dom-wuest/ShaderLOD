from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from training_loop.metrics import (
    MRSE_EPSILON,
    MRSETextureMetric,
    MRSETextureMetricGPU,
)


def _create_r32_texture(
    device: spy.Device, *, width: int, height: int, value: float
) -> spy.Texture:
    data = np.full((height, width), value, dtype=np.float32)
    return device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data,
    )


def _create_rgba32_texture(
    device: spy.Device, *, width: int, height: int, value: float
) -> spy.Texture:
    data = np.full((height, width, 4), value, dtype=np.float32)
    return device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data,
    )


def _create_unsupported_texture_or_skip(device: spy.Device) -> spy.Texture:
    candidates = (
        (spy.Format.r8_uint, np.uint8, (8, 8)),
        (spy.Format.r16_uint, np.uint16, (8, 8)),
        (spy.Format.rgba8_uint, np.uint8, (8, 8, 4)),
    )

    for fmt, dtype, shape in candidates:
        try:
            data = np.full(shape, 1, dtype=dtype)
            return device.create_texture(
                width=8,
                height=8,
                format=fmt,
                usage=spy.TextureUsage.shader_resource,
                data=data,
            )
        except Exception:
            continue

    pytest.skip(
        "Could not create a uint texture format on this device for edge-case test"
    )


def _expected_mrse(reference: float, inference: float) -> float:
    """Reference relMSE for a per-channel constant pair, epsilon = MRSE_EPSILON."""
    diff = reference - inference
    return (diff * diff) / (reference * reference + MRSE_EPSILON)


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(enable_debug_layers=False)
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device available: {exc}")


@pytest.fixture(scope="module")
def disk_texture(device: spy.Device) -> spy.Texture:
    texture_path = (
        Path(__file__).resolve().parent.parent
        / "samples"
        / "SlangpyTraining"
        / "nvidia-logo.png"
    )
    return spy.TextureLoader(device).load_texture(
        texture_path,
        options={"load_as_srgb": False},
    )


def test_mrse_known_constant_images_cpu(device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=64, height=64, value=0.6)
    inference = _create_r32_texture(device, width=64, height=64, value=0.3)

    metric = MRSETextureMetric()
    mrse = metric.compute(reference_texture=reference, inference_texture=inference)

    np.testing.assert_allclose(mrse, _expected_mrse(0.6, 0.3), rtol=0.0, atol=1e-6)


def test_mrse_known_constant_images_gpu(device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=64, height=64, value=0.6)
    inference = _create_r32_texture(device, width=64, height=64, value=0.3)

    metric = MRSETextureMetricGPU(device)
    mrse = metric.compute(reference_texture=reference, inference_texture=inference)

    np.testing.assert_allclose(mrse, _expected_mrse(0.6, 0.3), rtol=0.0, atol=1e-6)


def test_mrse_rgba_uses_rgb_only(device: spy.Device) -> None:
    reference = _create_rgba32_texture(device, width=32, height=16, value=0.5)
    inference = _create_rgba32_texture(device, width=32, height=16, value=0.25)

    cpu_metric = MRSETextureMetric()
    gpu_metric = MRSETextureMetricGPU(device)

    expected = _expected_mrse(0.5, 0.25)
    mrse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mrse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    np.testing.assert_allclose(mrse_cpu, expected, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(mrse_gpu, expected, rtol=0.0, atol=1e-6)


def test_mrse_zero_for_same_disk_image_cpu(disk_texture: spy.Texture) -> None:
    metric = MRSETextureMetric()
    mrse = metric.compute(
        reference_texture=disk_texture,
        inference_texture=disk_texture,
    )
    np.testing.assert_allclose(mrse, 0.0, rtol=0.0, atol=0.0)


def test_mrse_zero_for_same_disk_image_gpu(
    device: spy.Device, disk_texture: spy.Texture
) -> None:
    metric = MRSETextureMetricGPU(device)
    mrse = metric.compute(
        reference_texture=disk_texture,
        inference_texture=disk_texture,
    )
    np.testing.assert_allclose(mrse, 0.0, rtol=0.0, atol=0.0)


def test_cpu_gpu_mrse_match(device: spy.Device) -> None:
    rng = np.random.default_rng(11)
    reference_data = rng.random((48, 96), dtype=np.float32)
    inference_data = rng.random((48, 96), dtype=np.float32)

    reference = device.create_texture(
        width=96,
        height=48,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=reference_data,
    )
    inference = device.create_texture(
        width=96,
        height=48,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=inference_data,
    )

    cpu_metric = MRSETextureMetric()
    gpu_metric = MRSETextureMetricGPU(device)

    mrse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mrse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )

    np.testing.assert_allclose(mrse_gpu, mrse_cpu, rtol=0.0, atol=1e-6)


def test_cpu_gpu_mrse_match_rgba(device: spy.Device) -> None:
    rng = np.random.default_rng(29)
    reference_data = rng.random((24, 40, 4), dtype=np.float32)
    inference_data = rng.random((24, 40, 4), dtype=np.float32)

    reference = device.create_texture(
        width=40,
        height=24,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=reference_data,
    )
    inference = device.create_texture(
        width=40,
        height=24,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=inference_data,
    )

    cpu_metric = MRSETextureMetric()
    gpu_metric = MRSETextureMetricGPU(device)

    mrse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mrse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )

    np.testing.assert_allclose(mrse_gpu, mrse_cpu, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mrse_rejects_different_resolutions(
    metric_kind: str, device: spy.Device
) -> None:
    reference = _create_r32_texture(device, width=32, height=16, value=0.4)
    inference = _create_r32_texture(device, width=31, height=16, value=0.2)

    metric = (
        MRSETextureMetric() if metric_kind == "cpu" else MRSETextureMetricGPU(device)
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        metric.compute(reference_texture=reference, inference_texture=inference)


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mrse_rejects_different_formats(metric_kind: str, device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=32, height=16, value=0.4)
    inference_data = np.full((16, 32), 128, dtype=np.uint8)
    inference = device.create_texture(
        width=32,
        height=16,
        format=spy.Format.r8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=inference_data,
    )

    metric = (
        MRSETextureMetric() if metric_kind == "cpu" else MRSETextureMetricGPU(device)
    )
    with pytest.raises(ValueError, match="format mismatch"):
        metric.compute(reference_texture=reference, inference_texture=inference)


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mrse_rejects_unsupported_uint_format(
    metric_kind: str, device: spy.Device
) -> None:
    unsupported = _create_unsupported_texture_or_skip(device)
    metric = (
        MRSETextureMetric() if metric_kind == "cpu" else MRSETextureMetricGPU(device)
    )
    with pytest.raises(ValueError, match="unsupported format type"):
        metric.compute(reference_texture=unsupported, inference_texture=unsupported)
