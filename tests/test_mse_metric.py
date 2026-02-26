from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from training_loop.metrics import MSETextureMetric, MSETextureMetricGPU

_WIDTH_4K = 3840
_HEIGHT_4K = 2160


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


def test_mse_known_constant_images_cpu(device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=64, height=64, value=0.6)
    inference = _create_r32_texture(device, width=64, height=64, value=0.3)

    metric = MSETextureMetric()
    mse = metric.compute(reference_texture=reference, inference_texture=inference)

    expected = (0.6 - 0.3) ** 2
    np.testing.assert_allclose(mse, expected, rtol=0.0, atol=1e-6)


def test_mse_known_constant_images_gpu(device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=64, height=64, value=0.6)
    inference = _create_r32_texture(device, width=64, height=64, value=0.3)

    metric = MSETextureMetricGPU(device)
    mse = metric.compute(reference_texture=reference, inference_texture=inference)

    expected = (0.6 - 0.3) ** 2
    np.testing.assert_allclose(mse, expected, rtol=0.0, atol=1e-6)


def test_mse_known_constant_images_4k_cpu_gpu(device: spy.Device) -> None:
    reference = _create_r32_texture(
        device, width=_WIDTH_4K, height=_HEIGHT_4K, value=0.6
    )
    inference = _create_r32_texture(
        device, width=_WIDTH_4K, height=_HEIGHT_4K, value=0.3
    )

    cpu_metric = MSETextureMetric()
    gpu_metric = MSETextureMetricGPU(device)

    mse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )

    expected = (0.6 - 0.3) ** 2
    np.testing.assert_allclose(mse_cpu, expected, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(mse_gpu, expected, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(mse_gpu, mse_cpu, rtol=0.0, atol=1e-6)


def test_mse_zero_for_same_disk_image_cpu(disk_texture: spy.Texture) -> None:
    metric = MSETextureMetric()
    mse = metric.compute(
        reference_texture=disk_texture,
        inference_texture=disk_texture,
    )
    np.testing.assert_allclose(mse, 0.0, rtol=0.0, atol=0.0)


def test_mse_zero_for_same_disk_image_gpu(
    device: spy.Device, disk_texture: spy.Texture
) -> None:
    metric = MSETextureMetricGPU(device)
    mse = metric.compute(
        reference_texture=disk_texture,
        inference_texture=disk_texture,
    )
    np.testing.assert_allclose(mse, 0.0, rtol=0.0, atol=0.0)


def test_cpu_gpu_mse_match(device: spy.Device) -> None:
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

    cpu_metric = MSETextureMetric()
    gpu_metric = MSETextureMetricGPU(device)

    mse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )

    np.testing.assert_allclose(mse_gpu, mse_cpu, rtol=0.0, atol=1e-6)


def test_cpu_gpu_mse_match_4k(device: spy.Device) -> None:
    rng = np.random.default_rng(101)
    reference_data = rng.random((_HEIGHT_4K, _WIDTH_4K), dtype=np.float32)
    inference_data = rng.random((_HEIGHT_4K, _WIDTH_4K), dtype=np.float32)

    reference = device.create_texture(
        width=_WIDTH_4K,
        height=_HEIGHT_4K,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=reference_data,
    )
    inference = device.create_texture(
        width=_WIDTH_4K,
        height=_HEIGHT_4K,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=inference_data,
    )

    cpu_metric = MSETextureMetric()
    gpu_metric = MSETextureMetricGPU(device)

    mse_cpu = cpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )
    mse_gpu = gpu_metric.compute(
        reference_texture=reference, inference_texture=inference
    )

    np.testing.assert_allclose(mse_gpu, mse_cpu, rtol=0.0, atol=1e-6)


def test_gpu_metric_context_reuse(device: spy.Device) -> None:
    metric = MSETextureMetricGPU(device)

    r1 = _create_r32_texture(device, width=32, height=16, value=0.1)
    i1 = _create_r32_texture(device, width=32, height=16, value=0.3)
    metric.compute(reference_texture=r1, inference_texture=i1)

    assert 1 in metric._contexts
    one_channel_context = metric._contexts[1]
    one_channel_error_texture = one_channel_context.error_texture
    assert one_channel_error_texture is not None

    r2 = _create_r32_texture(device, width=32, height=16, value=0.7)
    i2 = _create_r32_texture(device, width=32, height=16, value=0.2)
    metric.compute(reference_texture=r2, inference_texture=i2)

    assert metric._contexts[1] is one_channel_context
    assert metric._contexts[1].error_texture is one_channel_error_texture

    r4 = _create_rgba32_texture(device, width=32, height=16, value=0.5)
    i4 = _create_rgba32_texture(device, width=32, height=16, value=0.25)
    metric.compute(reference_texture=r4, inference_texture=i4)

    assert 4 in metric._contexts
    assert metric._contexts[1] is one_channel_context
    assert len(metric._contexts) >= 2


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mse_rejects_different_resolutions(
    metric_kind: str, device: spy.Device
) -> None:
    reference = _create_r32_texture(device, width=32, height=16, value=0.4)
    inference = _create_r32_texture(device, width=31, height=16, value=0.2)

    metric = MSETextureMetric() if metric_kind == "cpu" else MSETextureMetricGPU(device)
    with pytest.raises(ValueError, match="shape mismatch"):
        metric.compute(reference_texture=reference, inference_texture=inference)


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mse_rejects_different_formats(metric_kind: str, device: spy.Device) -> None:
    reference = _create_r32_texture(device, width=32, height=16, value=0.4)
    inference_data = np.full((16, 32), 128, dtype=np.uint8)
    inference = device.create_texture(
        width=32,
        height=16,
        format=spy.Format.r8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=inference_data,
    )

    metric = MSETextureMetric() if metric_kind == "cpu" else MSETextureMetricGPU(device)
    with pytest.raises(ValueError, match="format mismatch"):
        metric.compute(reference_texture=reference, inference_texture=inference)


@pytest.mark.parametrize("metric_kind", ["cpu", "gpu"])
def test_mse_rejects_unsupported_uint_format(
    metric_kind: str, device: spy.Device
) -> None:
    unsupported = _create_unsupported_texture_or_skip(device)
    metric = MSETextureMetric() if metric_kind == "cpu" else MSETextureMetricGPU(device)
    with pytest.raises(ValueError, match="unsupported format type"):
        metric.compute(reference_texture=unsupported, inference_texture=unsupported)
