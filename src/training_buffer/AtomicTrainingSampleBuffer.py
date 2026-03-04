import slangpy as spy
import numpy as np
from pathlib import Path
from typing import Any

from adapter.RenderAttachment import RenderAttachment

TRAINING_BUFFER_SHADER_PATH = Path(__file__).parent / "shaders"


class AtomicTrainingSampleBuffer:
    """GPU-side append-only sample buffer with an atomic write counter.

    This class is intended for renderer-driven dataset collection where many shader
    invocations append samples concurrently in arbitrary order.

    The backing storage is:
    - `data`: a flat structured buffer storing packed sample rows
    - `counter`: a single `uint` incremented atomically by shader threads

    Each appended sample is expected to contain `elem_size` scalar values.

    Args:
        device: SlangPy device that allocates and owns the GPU buffers.
        dtype: Element scalar type (`float16` or `float32` typically).
        elem_size: Number of scalar values in one logical sample row.
        num_elems: Maximum number of sample rows stored in `data`.
        acceptance_probability: Optional probability used by shader-side logic to
            probabilistically accept candidate samples.
    """

    def __init__(
        self,
        device: spy.Device,
        dtype: spy.DataType,
        elem_size: int,
        num_elems: int,
        acceptance_probability: float = 1.0,
    ):
        if elem_size <= 0:
            raise ValueError("elem_size must be > 0")
        if num_elems <= 0:
            raise ValueError("num_elems must be > 0")
        if acceptance_probability < 0.0 or acceptance_probability > 1.0:
            raise ValueError("acceptance_probability must be within [0, 1]")

        self.device = device
        self.dtype = dtype
        self.np_dtype = np.float16 if dtype == spy.DataType.float16 else np.float32
        self.dtype_size = 2 if dtype == spy.DataType.float16 else 4
        self.acceptance_probability = acceptance_probability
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

        This does not clear buffer contents in `data`; it only resets how many
        entries are considered valid.
        """
        self.counter.copy_from_numpy(np.array([0], dtype=np.uint32))

    def get_write_count(self) -> int:
        """Return the raw number of attempted appends.

        The value may exceed `num_elems` when shader threads keep appending after
        capacity is reached.
        """
        return self.counter.to_numpy()[0]

    def get_count(self) -> int:
        """Return the number of readable sample rows currently stored.

        This value is clamped to `num_elems`.
        """
        return min(self.counter.to_numpy()[0], self.num_elems)

    def get_data(self) -> np.ndarray:
        """Read back valid sample rows as a `numpy.ndarray`.

        Returns:
            Array with shape `(get_count(), elem_size)` and dtype matching `dtype`.
        """
        return (
            self.data.to_numpy()
            .view(self.np_dtype)[: self.get_count() * self.elem_size]
            .reshape(-1, self.elem_size)
        )

    @property
    def type_name(self) -> str:
        """Return the Slang generic type name for this buffer."""
        dtype_name = "half" if self.dtype == spy.DataType.float16 else "float"
        return f"AtomicTrainingSampleBuffer<{dtype_name}, {self.elem_size}>"

    def get_this(self) -> dict[str, Any]:
        """Return shader-binding payload for direct cursor assignment.

        This is a low-level helper for integrations that bind fields manually.
        Prefer `AtomicTrainingSampleBufferAttachment` for renderer integration.
        """
        return {
            "data": self.data,
            "counter": self.counter,
            "maxEntries": self.num_elems,
        }


class AtomicTrainingSampleBufferAttachment(RenderAttachment):
    """Renderer attachment that binds an atomic sample buffer to shader fields.

    Required shader fields are derived from `name_prefix`:
    - `<prefix>_data` (`RWStructuredBuffer`)
    - `<prefix>_counter` (`RWByteAddressBuffer`)
    - `<prefix>_maxEntries` (`uint`)
    - `<prefix>_acceptanceProbability` (`float`)
    """

    def __init__(
        self,
        training_buffer: AtomicTrainingSampleBuffer,
        name_prefix: str = "tb",
    ):
        """Create an attachment for a specific atomic sample buffer."""
        self.training_buffer = training_buffer
        self.name_prefix = name_prefix

    def attach(self, cursor: spy.ShaderCursor) -> None:
        """Attach the atomic sample buffer to the provided shader cursor.

        Raises:
            ValueError: If one or more required shader fields are missing.
        """
        data_name = f"{self.name_prefix}_data"
        counter_name = f"{self.name_prefix}_counter"
        maxEntriesName = f"{self.name_prefix}_maxEntries"
        acceptanceProbName = f"{self.name_prefix}_acceptanceProbability"

        if (
            not cursor.has_field(data_name)
            or not cursor.has_field(counter_name)
            or not cursor.has_field(maxEntriesName)
            or not cursor.has_field(acceptanceProbName)
        ):
            raise ValueError(
                f"Shader cursor must have fields '{data_name}', '{counter_name}', "
                f"'{maxEntriesName}', and '{acceptanceProbName}' for "
                "AtomicTrainingSampleBufferAttachment"
            )
        cursor[data_name] = self.training_buffer.data
        cursor[counter_name] = self.training_buffer.counter
        cursor[acceptanceProbName] = self.training_buffer.acceptance_probability
        cursor[maxEntriesName] = self.training_buffer.num_elems
