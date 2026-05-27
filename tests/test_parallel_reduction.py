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


def _make_float_ndbuffer(device: spy.Device, values: np.ndarray) -> spy.NDBuffer:
    assert values.dtype == np.float32 and values.ndim == 1
    buf = spy.NDBuffer(device, "float", shape=(values.shape[0],))
    buf.copy_from_numpy(values)
    return buf


def test_channels_specialization_shared_across_textures_and_buffers(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    rgba_expected = _sum_over_pixels(input_texture.to_numpy())
    rgba_first = reducer.reduce_texture_sum(input_texture)

    gray_width, gray_height = 37, 41
    gray_values = np.random.default_rng(3).random(
        (gray_height, gray_width), dtype=np.float32
    )
    gray_texture = device.create_texture(
        width=gray_width,
        height=gray_height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=gray_values,
    )
    gray_expected = _sum_over_pixels(gray_values)
    gray_sum = reducer.reduce_texture_sum(gray_texture)

    buf_values = np.random.default_rng(5).random(12345, dtype=np.float32)
    buf = _make_float_ndbuffer(device, buf_values)
    buf_expected = buf_values.astype(np.float64).sum()
    buf_sum = reducer.reduce_buffer_sum(buf)

    rgba_second = reducer.reduce_texture_sum(input_texture)

    np.testing.assert_allclose(rgba_first, rgba_expected)
    np.testing.assert_allclose(gray_sum, gray_expected)
    np.testing.assert_allclose(buf_sum[0], buf_expected)
    np.testing.assert_allclose(rgba_second, rgba_expected)

    # Exactly one context per channel count, shared across texture and buffer paths.
    assert set(reducer._contexts.keys()) == {1, 4}


@pytest.mark.parametrize("n", [1, 5, 1023, 1024, 1025, 100_000, 1_048_577, 5_000_000])
def test_reduce_buffer_sum_matches_high_precision_numpy(
    device: spy.Device, n: int
) -> None:
    values = np.random.default_rng(11 + n).random(n, dtype=np.float32)
    buf = _make_float_ndbuffer(device, values)

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_buffer_sum(buf)

    expected = values.astype(np.float64).sum()
    np.testing.assert_allclose(gpu_sum[0], expected)


@pytest.mark.parametrize("count", [1, 1023, 1024, 1025])
def test_reduce_buffer_sum_with_count_ignores_tail(
    device: spy.Device, count: int
) -> None:
    n = 5000
    values = np.random.default_rng(31 + count).random(n, dtype=np.float32)
    poisoned = values.copy()
    poisoned[count:] = 1e30  # detect any over-read into the unwritten tail
    buf = _make_float_ndbuffer(device, poisoned)

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_buffer_sum(buf, count=count)

    expected = values[:count].astype(np.float64).sum()
    np.testing.assert_allclose(gpu_sum[0], expected)


def test_reduce_buffer_sum_default_after_count_call(device: spy.Device) -> None:
    n = 5000
    values = np.random.default_rng(99).random(n, dtype=np.float32)
    buf = _make_float_ndbuffer(device, values)

    reducer = ParallelReducer(device)
    partial = reducer.reduce_buffer_sum(buf, count=1000)
    full = reducer.reduce_buffer_sum(buf)

    np.testing.assert_allclose(partial[0], values[:1000].astype(np.float64).sum())
    np.testing.assert_allclose(full[0], values.astype(np.float64).sum())


def test_reduce_buffer_sum_rejects_invalid_count(device: spy.Device) -> None:
    buf = _make_float_ndbuffer(device, np.zeros(10, dtype=np.float32))
    reducer = ParallelReducer(device)

    with pytest.raises(ValueError):
        reducer.reduce_buffer_sum(buf, count=0)
    with pytest.raises(ValueError):
        reducer.reduce_buffer_sum(buf, count=-1)
    with pytest.raises(ValueError):
        reducer.reduce_buffer_sum(buf, count=11)


def test_reduce_buffer_sum_reuse_grows_buffers(device: spy.Device) -> None:
    reducer = ParallelReducer(device)
    small_values = np.random.default_rng(112).random(500, dtype=np.float32)
    small_buf = _make_float_ndbuffer(device, small_values)
    small_sum = reducer.reduce_buffer_sum(small_buf)
    small_expected = small_values.astype(np.float64).sum()
    np.testing.assert_allclose(small_sum[0], small_expected)

    large_values = np.random.default_rng(221).random(2_500_000, dtype=np.float32)
    large_buf = _make_float_ndbuffer(device, large_values)
    large_sum = reducer.reduce_buffer_sum(large_buf)
    large_expected = large_values.astype(np.float64).sum()
    np.testing.assert_allclose(large_sum[0], large_expected)

    # Run small again to make sure the grown buffers still produce the right answer.
    small_sum_again = reducer.reduce_buffer_sum(small_buf)
    np.testing.assert_allclose(small_sum_again[0], small_expected)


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
