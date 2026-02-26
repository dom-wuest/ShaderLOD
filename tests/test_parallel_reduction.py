from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import ParallelReducer, create_spy_device


def _to_expected_float(texture_np: np.ndarray) -> np.ndarray:
    if np.issubdtype(texture_np.dtype, np.integer):
        info = np.iinfo(texture_np.dtype)
        return texture_np.astype(np.float64) / float(info.max)
    return texture_np.astype(np.float64)


def _sum_over_pixels(texture_np: np.ndarray) -> np.ndarray:
    return np.sum(_to_expected_float(texture_np).astype(np.float64), axis=(0, 1))


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(enable_debug_layers=False)
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device available: {exc}")


@pytest.fixture(scope="module")
def input_texture(device: spy.Device) -> spy.Texture:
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


def test_parallel_reduction_matches_numpy_sum(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    gpu_sum = reducer.reduce_texture_sum(input_texture)

    input_np = input_texture.to_numpy()
    expected_sum = _sum_over_pixels(input_np)

    # Parallel reductions change accumulation order, so allow small FP drift.
    np.testing.assert_allclose(gpu_sum, expected_sum)


def test_parallel_reduction_channel_swap(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    gpu_sum_1 = reducer.reduce_texture_sum(input_texture)

    input_np = input_texture.to_numpy()

    input_np_swapped = input_np[:, :, [2, 1, 0, 3]].copy()  # Swap R and B channels
    texture_swapped = device.create_texture(
        width=input_texture.width,
        height=input_texture.height,
        format=input_texture.format,
        usage=spy.TextureUsage.shader_resource,
        data=input_np_swapped,
    )

    gpu_sum_2 = reducer.reduce_texture_sum(texture_swapped)

    gpu_sum_2_swapped_back = gpu_sum_2[
        [2, 1, 0, 3]
    ]  # Swap back to original channel order

    np.testing.assert_allclose(gpu_sum_1, gpu_sum_2_swapped_back, rtol=0.0, atol=0.0)


def test_parallel_reducer_reuse_same_context(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    first = reducer.reduce_texture_sum(input_texture)
    second = reducer.reduce_texture_sum(input_texture)

    np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)


def test_parallel_reducer_reuse_across_channel_counts(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    rgba_expected = _sum_over_pixels(input_texture.to_numpy())
    rgba_first = reducer.reduce_texture_sum(input_texture)

    width, height = 19, 17
    gray_values = np.random.default_rng(13).random((height, width), dtype=np.float32)
    gray_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=gray_values,
    )
    gray_expected = _sum_over_pixels(gray_values)
    gray_sum = reducer.reduce_texture_sum(gray_texture)

    rgba_second = reducer.reduce_texture_sum(input_texture)

    np.testing.assert_allclose(rgba_first, rgba_expected)
    np.testing.assert_allclose(gray_sum, gray_expected)
    np.testing.assert_allclose(rgba_second, rgba_expected)


def test_parallel_reduction_single_channel_texture_small(device: spy.Device) -> None:
    width, height = 65, 33
    values = np.random.default_rng(7).random((height, width), dtype=np.float32)
    input_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=values,
    )

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)
    expected_sum = _sum_over_pixels(values)

    np.testing.assert_allclose(gpu_sum, expected_sum)


def test_parallel_reduction_single_channel_texture_large(device: spy.Device) -> None:
    width, height = 4096, 2160
    values = np.random.default_rng(7).random((height, width), dtype=np.float32)
    input_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=values,
    )

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)
    expected_sum = _sum_over_pixels(values)

    np.testing.assert_allclose(gpu_sum, expected_sum)


def test_parallel_reduction_single_channel_unorm(device: spy.Device) -> None:
    width, height = 4096, 2160
    values = np.random.default_rng(7).random((height, width), dtype=np.float32)
    values_uint = (values * 255).astype(np.uint8)
    input_texture_uint = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=values_uint,
    )

    input_np = input_texture_uint.to_numpy()
    expected_sum = _sum_over_pixels(input_np)

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture_uint)

    np.testing.assert_allclose(gpu_sum, expected_sum)


def test_rgba_gaussian(device: spy.Device) -> None:
    width, height = 1920, 1080
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xv, yv = np.meshgrid(x, y)
    sigma = 0.5
    gaussian_r = np.exp(-(xv**2 + yv**2) / (2 * sigma**2)).astype(np.float32)
    gaussian_g = np.exp(-((xv - 0.5) ** 2 + (yv - 0.5) ** 2) / (2 * sigma**2)).astype(
        np.float32
    )
    gaussian_b = np.exp(-((xv + 0.5) ** 2 + (yv + 0.5) ** 2) / (2 * sigma**2)).astype(
        np.float32
    )
    gaussian_a = np.ones_like(gaussian_r, dtype=np.float32)
    gaussian = np.stack([gaussian_r, gaussian_g, gaussian_b, gaussian_a], axis=-1)

    gaussian_uint8 = (gaussian * 255).astype(np.uint8)
    input_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=gaussian_uint8,
    )

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)

    input_np = input_texture.to_numpy()
    expected_sum = _sum_over_pixels(input_np)

    np.testing.assert_allclose(gpu_sum, expected_sum)


def test_single_gaussian_channel(device: spy.Device) -> None:
    width, height = 1920, 1080
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xv, yv = np.meshgrid(x, y)
    sigma = 0.5
    gaussian_r = np.exp(-(xv**2 + yv**2) / (2 * sigma**2)).astype(np.float32)

    gaussian_uint8 = (gaussian_r * 255).astype(np.uint8)
    input_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=gaussian_uint8,
    )

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)

    input_np = input_texture.to_numpy()
    expected_sum = _sum_over_pixels(input_np)

    np.testing.assert_allclose(gpu_sum, expected_sum)
