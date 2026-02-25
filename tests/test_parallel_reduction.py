from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import ParallelReducer, create_spy_device


def _to_expected_float(texture_np: np.ndarray) -> np.ndarray:
    if np.issubdtype(texture_np.dtype, np.integer):
        info = np.iinfo(texture_np.dtype)
        return texture_np.astype(np.float32) / float(info.max)
    return texture_np.astype(np.float32)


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
    expected_sum = np.sum(_to_expected_float(input_np), axis=(0, 1))

    # Parallel reductions change accumulation order, so allow small FP drift.
    np.testing.assert_allclose(gpu_sum, expected_sum, rtol=2e-3, atol=1.0)


def test_parallel_reducer_reuse_same_context(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device)

    first = reducer.reduce_texture_sum(input_texture)
    second = reducer.reduce_texture_sum(input_texture)

    np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)


def test_parallel_reduction_single_channel_texture(device: spy.Device) -> None:
    width, height = 65, 33
    values = np.random.default_rng(7).random((height, width), dtype=np.float32)
    input_texture = device.create_texture(
        width=width,
        height=height,
        format=spy.Format.r32_float,
        usage=spy.TextureUsage.shader_resource,
        data=values,
    )

    reducer = ParallelReducer(device, channel_count=1)
    gpu_sum = reducer.reduce_texture_sum(input_texture)
    expected_sum = np.array([float(np.sum(values, dtype=np.float64))], dtype=np.float32)

    np.testing.assert_allclose(gpu_sum, expected_sum, rtol=2e-3, atol=1e-2)


def test_parallel_reduction_rejects_channel_mismatch(
    input_texture: spy.Texture, device: spy.Device
) -> None:
    reducer = ParallelReducer(device, channel_count=1)
    with pytest.raises(ValueError, match="channel mismatch"):
        reducer.reduce_texture_sum(input_texture)
