from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy


REDUCTION_SHADER_PATH = Path(__file__).parent / "shaders" / "reduction.cs.slang"


@dataclass(frozen=True)
class _TileLayout:
    width: int
    height: int

    @property
    def tile_count(self) -> int:
        return self.width * self.height


class ParallelReducer:
    """Reusable GPU parallel reduction for float4 texture sums.

    This class keeps shader programs, kernels, and temporary buffers alive
    across calls to avoid repeated setup overhead.
    """

    def __init__(self, device: spy.Device, channel_count: int = 4) -> None:
        if channel_count <= 0:
            raise ValueError("channel_count must be > 0")

        self.device = device
        self.channel_count = channel_count
        self._element_size_bytes = self.channel_count * 4
        # In Slangpy 0.38.1, loading from file path is more robust than module name lookup.
        initial_program = device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["initialPass"],
            additional_source=f"export static const int CHANNELS = {self.channel_count};",
        )
        final_program = device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["finalPass"],
            additional_source=f"export static const int CHANNELS = {self.channel_count};",
        )

        self._initial_kernel = device.create_compute_kernel(initial_program)
        self._final_kernel = device.create_compute_kernel(final_program)

        self._buffers: list[spy.Buffer] | None = None
        self._max_tile_count = 0

    @staticmethod
    def _tile_layout_for_resolution(resolution: tuple[int, int]) -> _TileLayout:
        return _TileLayout(
            width=(resolution[0] + 31) // 32,
            height=(resolution[1] + 31) // 32,
        )

    def _ensure_buffers(self, tile_count: int) -> None:
        if self._buffers is not None and tile_count <= self._max_tile_count:
            return

        level0_count = max(1, tile_count)
        level1_count = max(1, (level0_count + 1023) // 1024)

        self._buffers = [
            self.device.create_buffer(
                element_count=level0_count,
                struct_size=self._element_size_bytes,
                usage=spy.BufferUsage.unordered_access,
            ),
            self.device.create_buffer(
                element_count=level1_count,
                struct_size=self._element_size_bytes,
                usage=spy.BufferUsage.unordered_access,
            ),
        ]
        self._max_tile_count = tile_count

    def _validate_input_texture(self, input_texture: spy.Texture) -> None:
        if input_texture.type != spy.TextureType.texture_2d:
            raise ValueError(
                f"ParallelReducer expects a 2D texture, got {input_texture.type!s}"
            )

        format_info = spy.get_format_info(input_texture.format)
        if format_info.channel_count != self.channel_count:
            raise ValueError(
                "Texture format channel mismatch for reduction: "
                f"reducer channel_count={self.channel_count}, "
                f"texture format={format_info.name}, "
                f"format channel_count={format_info.channel_count}"
            )

        if format_info.is_depth or format_info.is_stencil or format_info.is_compressed:
            raise ValueError(
                "Unsupported texture format for reduction: "
                f"{format_info.name} (depth/stencil/compressed formats are not supported)"
            )

        if format_info.type in (
            spy.FormatType.unknown,
            spy.FormatType.uint,
            spy.FormatType.sint,
        ):
            raise ValueError(
                "Unsupported texture format type for float reduction: "
                f"{format_info.name} ({format_info.type})"
            )

    def reduce_texture_sum(self, input_texture: spy.Texture) -> np.ndarray:
        """Return sum over all pixels as float32 vector of length channel_count."""
        self._validate_input_texture(input_texture)

        resolution = (input_texture.width, input_texture.height)
        tiles = self._tile_layout_for_resolution(resolution)
        self._ensure_buffers(tiles.tile_count)

        assert self._buffers is not None

        self._initial_kernel.dispatch(
            thread_count=[resolution[0], resolution[1], 1],
            gResolution=[resolution[0], resolution[1]],
            gNumTiles=[tiles.width, tiles.height],
            gInput=input_texture,
            gResult=self._buffers[0],
        )

        elems = tiles.tile_count
        buffer_idx = 0

        while elems > 1:
            self._final_kernel.dispatch(
                thread_count=[elems, 1, 1],
                gElems=elems,
                gInput=self._buffers[buffer_idx],
                gResult=self._buffers[1 - buffer_idx],
            )
            buffer_idx = 1 - buffer_idx
            elems = (elems + 1023) // 1024

        reduced_np = (
            self._buffers[buffer_idx]
            .to_numpy()
            .view(np.float32)
            .reshape(-1, self.channel_count)
        )
        return reduced_np[0].copy()
