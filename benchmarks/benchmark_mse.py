from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pytest_benchmark.fixture import BenchmarkFixture
import slangpy as spy

from common import create_spy_device
from training_loop.metrics import MSETextureMetric, MSETextureMetricGPU

WIDTH_4K = 3840
HEIGHT_4K = 2160


def _create_r32_texture_from_data(device: spy.Device, data: np.ndarray) -> spy.Texture:
    return device.create_texture(
        width=int(data.shape[1]),
        height=int(data.shape[0]),
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=data,
    )


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(enable_debug_layers=False)
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device available: {exc}")


@pytest.fixture(scope="module")
def texture_pair_4k_constant(device: spy.Device) -> tuple[spy.Texture, spy.Texture]:
    reference_data = np.full((HEIGHT_4K, WIDTH_4K), 0.6, dtype=np.float32)
    inference_data = np.full((HEIGHT_4K, WIDTH_4K), 0.3, dtype=np.float32)
    return (
        _create_r32_texture_from_data(device, reference_data),
        _create_r32_texture_from_data(device, inference_data),
    )


@pytest.fixture(scope="module")
def texture_pair_4k_random(device: spy.Device) -> tuple[spy.Texture, spy.Texture]:
    rng = np.random.default_rng(123)
    reference_data = rng.random((HEIGHT_4K, WIDTH_4K), dtype=np.float32)
    inference_data = rng.random((HEIGHT_4K, WIDTH_4K), dtype=np.float32)
    return (
        _create_r32_texture_from_data(device, reference_data),
        _create_r32_texture_from_data(device, inference_data),
    )


@pytest.fixture(scope="module")
def texture_pair_from_disk(device: spy.Device) -> tuple[spy.Texture, spy.Texture]:
    texture_path = (
        Path(__file__).resolve().parent.parent
        / "samples"
        / "SlangpyTraining"
        / "nvidia-logo.png"
    )
    texture = spy.TextureLoader(device).load_texture(
        texture_path,
        options={"load_as_srgb": False},
    )
    return texture, texture


def _run_mse_cpu(
    metric: MSETextureMetric, pair: tuple[spy.Texture, spy.Texture]
) -> float:
    reference, inference = pair
    return metric.compute(reference_texture=reference, inference_texture=inference)


def _run_mse_gpu(
    metric: MSETextureMetricGPU, pair: tuple[spy.Texture, spy.Texture]
) -> float:
    reference, inference = pair
    return metric.compute(reference_texture=reference, inference_texture=inference)


@pytest.mark.benchmark(group="mse-4k-constant")
def test_benchmark_mse_cpu_4k_constant(
    benchmark: BenchmarkFixture,
    texture_pair_4k_constant: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetric()
    result = benchmark(_run_mse_cpu, metric, texture_pair_4k_constant)
    assert result >= 0.0


@pytest.mark.benchmark(group="mse-4k-constant")
def test_benchmark_mse_gpu_4k_constant(
    benchmark: BenchmarkFixture,
    device: spy.Device,
    texture_pair_4k_constant: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetricGPU(device)
    result = benchmark(_run_mse_gpu, metric, texture_pair_4k_constant)
    assert result >= 0.0


@pytest.mark.benchmark(group="mse-4k-random")
def test_benchmark_mse_cpu_4k_random(
    benchmark: BenchmarkFixture,
    texture_pair_4k_random: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetric()
    result = benchmark(_run_mse_cpu, metric, texture_pair_4k_random)
    assert result >= 0.0


@pytest.mark.benchmark(group="mse-4k-random")
def test_benchmark_mse_gpu_4k_random(
    benchmark: BenchmarkFixture,
    device: spy.Device,
    texture_pair_4k_random: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetricGPU(device)
    result = benchmark(_run_mse_gpu, metric, texture_pair_4k_random)
    assert result >= 0.0


@pytest.mark.benchmark(group="mse-disk-identical")
def test_benchmark_mse_cpu_disk_identical(
    benchmark: BenchmarkFixture,
    texture_pair_from_disk: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetric()
    result = benchmark(_run_mse_cpu, metric, texture_pair_from_disk)
    assert result >= 0.0


@pytest.mark.benchmark(group="mse-disk-identical")
def test_benchmark_mse_gpu_disk_identical(
    benchmark: BenchmarkFixture,
    device: spy.Device,
    texture_pair_from_disk: tuple[spy.Texture, spy.Texture],
) -> None:
    metric = MSETextureMetricGPU(device)
    result = benchmark(_run_mse_gpu, metric, texture_pair_from_disk)
    assert result >= 0.0
