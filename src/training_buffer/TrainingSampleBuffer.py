from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy

TRAINING_SAMPLE_BUFFER_SHADER_PATH = Path(__file__).parent / "shaders"


class TrainingSampleBuffer:
    """Fixed-size GPU buffer for training/evaluation samples.

    Unlike :class:`AtomicTrainingSampleBuffer`, this buffer does not support
    concurrent append and does not maintain an atomic counter. It stores a fixed
    number of sample rows that are read during optimization and validation.

    Args:
        device: SlangPy device owning the GPU memory.
        dtype: Scalar storage type (`float16` or `float32`).
        elem_size: Number of scalars in each logical sample row.
        num_elems: Number of logical rows in the dataset.
    """

    def __init__(
        self,
        device: spy.Device,
        dtype: spy.DataType,
        elem_size: int,
        num_elems: int,
    ) -> None:
        if elem_size <= 0:
            raise ValueError("elem_size must be > 0")
        if num_elems <= 0:
            raise ValueError("num_elems must be > 0")

        self.device = device
        self.dtype = dtype
        self.np_dtype = np.float16 if dtype == spy.DataType.float16 else np.float32
        self.dtype_size = 2 if dtype == spy.DataType.float16 else 4
        self.elem_size = elem_size
        self.num_elems = num_elems

        self.data = device.create_buffer(
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.shared,
            element_count=num_elems,
            struct_size=elem_size * self.dtype_size,
            label="TrainingSampleBufferData",
        )

    def copy_from_numpy(self, samples: np.ndarray) -> None:
        """Upload sample rows from CPU to GPU.

        Args:
            samples: Array with shape `(num_elems, elem_size)` and float dtype.
        """
        np_samples = np.asarray(samples)
        if np_samples.shape != (self.num_elems, self.elem_size):
            raise ValueError(
                "samples must match (num_elems, elem_size), got "
                f"{np_samples.shape}, expected {(self.num_elems, self.elem_size)}"
            )

        if np_samples.dtype != self.np_dtype:
            np_samples = np_samples.astype(self.np_dtype, copy=False)

        flat_view = np_samples.reshape(-1)
        self.data.copy_from_numpy(flat_view)

    def get_data(self) -> np.ndarray:
        """Read all dataset rows as a `(num_elems, elem_size)` numpy array."""
        return (
            self.data.to_numpy()
            .view(self.np_dtype)[: self.num_elems * self.elem_size]
            .reshape(self.num_elems, self.elem_size)
        )

    @property
    def type_name(self) -> str:
        """Return the matching Slang generic type name for this buffer."""
        dtype_name = "half" if self.dtype == spy.DataType.float16 else "float"
        return f"TrainingSampleBuffer<{dtype_name}, {self.elem_size}>"

    def get_this(self) -> dict[str, Any]:
        """Return low-level field mapping for SlangPy struct binding."""
        return {
            "data": self.data,
            "maxEntries": self.num_elems,
        }
