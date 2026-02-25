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

    def __init__(self, device: spy.Device) -> None:
        self.device = device

        # In Slangpy 0.38.1, loading from file path is more robust than module name lookup.
        initial_program = device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["initialPass"],
        )
        final_program = device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["finalPass"],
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
                struct_size=16,
                usage=spy.BufferUsage.unordered_access,
            ),
            self.device.create_buffer(
                element_count=level1_count,
                struct_size=16,
                usage=spy.BufferUsage.unordered_access,
            ),
        ]
        self._max_tile_count = tile_count

    def reduce_texture_sum(self, input_texture: spy.Texture) -> np.ndarray:
        """Return sum over all pixels as float32 RGBA vector."""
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
            self._buffers[buffer_idx].to_numpy().view(np.float32).reshape(-1, 4)
        )
        return reduced_np[0].copy()
