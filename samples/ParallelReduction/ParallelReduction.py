from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy

from common import ParallelReducer, create_spy_device


def _to_expected_float(texture_np: np.ndarray) -> np.ndarray:
    if np.issubdtype(texture_np.dtype, np.integer):
        info = np.iinfo(texture_np.dtype)
        return texture_np.astype(np.float32) / float(info.max)
    return texture_np.astype(np.float32)


def main() -> None:
    device = create_spy_device()

    input_texture = spy.TextureLoader(device).load_texture(
        Path(__file__).parent.parent / "SlangpyTraining" / "nvidia-logo.png",
        options={
            "load_as_srgb": False,
        },
    )

    reducer = ParallelReducer(device)
    gpu_sum = reducer.reduce_texture_sum(input_texture)

    print(f"GPU reduction sum (RGBA): {gpu_sum}")

    input_np = input_texture.to_numpy()
    input_np_float = _to_expected_float(input_np)
    cpu_sum = np.sum(input_np_float, axis=(0, 1))
    print(f"CPU sum (RGBA): {cpu_sum}")

    print(f"Absolute error: {np.abs(gpu_sum - cpu_sum)}")
    print(f"Relative error: {np.abs(gpu_sum - cpu_sum) / np.abs(cpu_sum)}")


if __name__ == "__main__":
    main()
