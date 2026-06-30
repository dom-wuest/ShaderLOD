from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy

from adapter.RenderAttachment import RenderAttachment

TRAINING_BUFFER_SHADER_PATH = Path(__file__).parent / "shaders"


class AtomicTrainingSampleBuffer:
    """GPU-side append-only sample buffer backed by an atomic write counter.

    Use this buffer only for concurrent sample collection where many shader
    invocations append samples in undefined order.

    Storage layout:
    - `data`: flat structured buffer containing packed sample rows
    - `counter`: one `uint` byte-address buffer incremented via atomics

    One logical sample contains `elem_size` scalar values.

    Args:
        device: SlangPy device owning the GPU buffers.
        dtype: Scalar element type (`float16` or `float32`).
        elem_size: Number of scalars in each logical sample row.
        num_elems: Maximum number of logical sample rows.
    """

    def __init__(
        self,
        device: spy.Device,
        dtype: spy.DataType,
        elem_size: int,
        num_elems: int,
    ):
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
            usage=spy.BufferUsage.shader_resource
            | spy.BufferUsage.shared
            | spy.BufferUsage.unordered_access,
            element_count=num_elems,
            struct_size=elem_size * self.dtype_size,
            label="AtomicTrainingSampleBufferData",
        )

        self.counter = device.create_buffer(
            usage=spy.BufferUsage.shader_resource
            | spy.BufferUsage.shared
            | spy.BufferUsage.unordered_access,
            element_count=1,
            struct_size=4,
            label="AtomicTrainingSampleBufferCounter",
            format=spy.Format.r32_uint,
            data=np.array([0], dtype=np.uint32),
        )

    def clear(self) -> None:
        """Reset the atomic write counter to zero.

        This does not clear underlying `data`; it only resets the valid sample
        count tracked by `counter`.
        """
        self.counter.copy_from_numpy(np.array([0], dtype=np.uint32))

    def get_write_count(self) -> int:
        """Return the raw number of append attempts.

        This may exceed `num_elems` when more threads append than capacity allows.
        """
        return int(self.counter.to_numpy()[0])

    def get_count(self) -> int:
        """Return the number of readable rows currently stored.

        The value is clamped to `num_elems`.
        """
        return min(int(self.counter.to_numpy()[0]), int(self.num_elems))

    def get_data(self) -> np.ndarray:
        """Read valid sample rows back to CPU memory.

        Returns:
            `numpy.ndarray` with shape `(get_count(), elem_size)`.
        """
        return (
            self.data.to_numpy()
            .view(self.np_dtype)[: self.get_count() * self.elem_size]
            .reshape(-1, self.elem_size)
        )

    @property
    def type_name(self) -> str:
        """Return the matching Slang generic type name for this instance."""
        dtype_name = "half" if self.dtype == spy.DataType.float16 else "float"
        return f"AtomicTrainingSampleBuffer<{dtype_name}, {self.elem_size}>"

    def get_this(self) -> dict[str, Any]:
        """Return low-level field mapping for SlangPy struct binding."""
        return {
            "data": self.data,
            "counter": self.counter,
            "maxEntries": self.num_elems,
        }


class AtomicTrainingSampleBufferAttachment(RenderAttachment):
    """Bind an :class:`AtomicTrainingSampleBuffer` to shader fields.

    Required shader fields for `name_prefix="tb"` are:
    - `tb_data`
    - `tb_counter`
    - `tb_maxEntries`

    Optional fields (bound only when the shader declares them) drive the
    per-sample acceptance gate emitted by the data-collection shader generator:
    - `tb_acceptanceProbability`
    - `tb_seed`
    """

    def __init__(
        self,
        training_buffer: AtomicTrainingSampleBuffer,
        name_prefix: str = "tb",
        acceptance_probability: float = 1.0,
        seed: int = 0,
    ):
        self.training_buffer = training_buffer
        self.name_prefix = name_prefix
        self.acceptance_probability = acceptance_probability
        self.seed = seed

    def attach(self, cursor: spy.ShaderCursor) -> None:
        """Attach the collector buffer to the target shader cursor.

        Raises:
            ValueError: If one or more required fields are not present.
        """
        data_name = f"{self.name_prefix}_data"
        counter_name = f"{self.name_prefix}_counter"
        max_entries_name = f"{self.name_prefix}_maxEntries"

        if (
            not cursor.has_field(data_name)
            or not cursor.has_field(counter_name)
            or not cursor.has_field(max_entries_name)
        ):
            raise ValueError(
                f"Shader cursor must have fields '{data_name}', '{counter_name}', "
                f"and '{max_entries_name}' for AtomicTrainingSampleBufferAttachment"
            )

        cursor[data_name] = self.training_buffer.data
        cursor[counter_name] = self.training_buffer.counter
        cursor[max_entries_name] = self.training_buffer.num_elems

        # Optional acceptance-gate uniforms — only present in collection shaders
        # generated with the acceptance-probability feature. Guard with
        # has_field so older shaders / other consumers of this attachment work.
        acceptance_name = f"{self.name_prefix}_acceptanceProbability"
        seed_name = f"{self.name_prefix}_seed"
        if cursor.has_field(acceptance_name):
            cursor[acceptance_name] = float(self.acceptance_probability)
        if cursor.has_field(seed_name):
            cursor[seed_name] = np.uint32(self.seed & 0xFFFFFFFF)
