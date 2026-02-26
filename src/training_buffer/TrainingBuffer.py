import slangpy as spy
import numpy as np
from pathlib import Path

from adapter.RenderAttachment import RenderAttachment

TRAINING_BUFFER_SHADER_PATH = Path(__file__).parent / "shaders"


class TrainingBuffer:
    def __init__(
        self,
        device: spy.Device,
        dtype: spy.DataType,
        elem_size: int,
        num_elems: int,
        acceptance_probability: float = 1.0,
    ):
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
            label="TrainingBufferData",
        )

        self.counter = device.create_buffer(
            usage=spy.BufferUsage.shader_resource
            | spy.BufferUsage.shared
            | spy.BufferUsage.unordered_access,
            element_count=1,
            struct_size=4,
            label="TrainingBufferCounter",
            format=spy.Format.r32_uint,
            data=np.array([0], dtype=np.uint32),
        )

    def clear(self):
        """Reset the atomic counter to zero."""
        self.counter.copy_from_numpy(np.array([0], dtype=np.uint32))

    def get_write_count(self) -> int:
        """
        Get the number of writes to the training buffer.
        This might be more than num_elems if the shader attempted to write more entries than the buffer can hold.
        """
        return self.counter.to_numpy()[0]

    def get_count(self) -> int:
        """Read back the current count from the counter buffer. It is bounded by num_elems."""
        return min(self.counter.to_numpy()[0], self.num_elems)

    def get_data(self) -> np.ndarray:
        """Read back the buffer data as a numpy array."""
        return (
            self.data.to_numpy()
            .view(self.np_dtype)[: self.get_count() * self.elem_size]
            .reshape(-1, self.elem_size)
        )

    @property
    def type_name(self) -> str:
        """Get the Slang type name for the elements stored in the training buffer."""
        dtype_name = "half" if self.dtype == spy.DataType.float16 else "float"
        return f"TrainingBuffer<{dtype_name}, {self.elem_size}>"

    def get_this(self):
        return {
            "data": self.data,
            "counter": self.counter,
            "maxEntries": self.num_elems,
        }


class TrainingBufferAttachment(RenderAttachment):
    """Render attachment that manages a training buffer and its associated counter."""

    def __init__(self, training_buffer: TrainingBuffer, name_prefix: str = "tb"):
        self.training_buffer = training_buffer
        self.name_prefix = name_prefix

    def attach(self, cursor: spy.ShaderCursor):
        """Attach the training buffer and counter to the shader cursor with the specified name prefix."""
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
                f"Shader cursor must have fields '{data_name}', '{counter_name}', '{maxEntriesName}', and '{acceptanceProbName}' for TrainingBufferAttachment"
            )
        cursor[data_name] = self.training_buffer.data
        cursor[counter_name] = self.training_buffer.counter
        cursor[acceptanceProbName] = self.training_buffer.acceptance_probability
        cursor[maxEntriesName] = self.training_buffer.num_elems
