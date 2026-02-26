from pathlib import Path

import numpy as np
import slangpy as spy

from common import ParallelReducer, create_spy_device


def _to_expected_float(texture_np: np.ndarray) -> np.ndarray:
    if np.issubdtype(texture_np.dtype, np.integer):
        info = np.iinfo(texture_np.dtype)
        return texture_np.astype(np.float64) / float(info.max)
    return texture_np.astype(np.float64)


def _to_grayscale(texture_np: np.ndarray) -> np.ndarray:
    if texture_np.ndim == 2:
        return texture_np

    if texture_np.ndim == 3 and texture_np.shape[2] >= 3:
        texture_np = texture_np[:, :, :3]  # drop alpha channel if present
        return np.sum(texture_np, axis=2) / 3.0

    raise ValueError(
        f"Unsupported texture shape for grayscale conversion: {texture_np.shape}"
    )


def main() -> None:
    device = create_spy_device()

    input_texture = spy.TextureLoader(device).load_texture(
        Path(__file__).parent.parent / "SlangpyTraining" / "nvidia-logo.png",
        options={
            "load_as_srgb": False,
        },
    )

    print(input_texture)

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)

    print(f"GPU reduction sum (RGBA): {gpu_sum}")

    input_np = input_texture.to_numpy()
    input_np_float = _to_expected_float(input_np)
    cpu_sum = np.sum(input_np_float, axis=(0, 1))
    print(f"CPU sum (RGBA): {cpu_sum}")

    print(f"Absolute error: {np.abs(gpu_sum - cpu_sum)}")
    print(f"Relative error: {np.abs(gpu_sum - cpu_sum) / np.abs(cpu_sum)}")

    texture_gray_np = _to_grayscale(input_np)
    texture_gray = device.create_texture(
        width=texture_gray_np.shape[1],
        height=texture_gray_np.shape[0],
        format=spy.Format.r8_unorm,
        usage=spy.TextureUsage.shader_resource,
        data=texture_gray_np,
    )
    print(texture_gray)

    reducer_gray = ParallelReducer(device, channel_count=1)
    gpu_sum_gray = reducer_gray.reduce_texture_sum(texture_gray)
    input_np = texture_gray.to_numpy()
    input_np_float = _to_expected_float(input_np)
    cpu_sum = np.sum(input_np_float, axis=(0, 1))
    print(f"GPU reduction sum (grayscale): {gpu_sum_gray[0]}")
    print(f"CPU sum (grayscale): {cpu_sum}")
    print(f"Absolute error: {abs(gpu_sum_gray[0] - cpu_sum)}")
    print(f"Relative error: {abs(gpu_sum_gray[0] - cpu_sum) / abs(cpu_sum)}")


if __name__ == "__main__":
    main()
