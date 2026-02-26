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


@dataclass
class _ReductionContext:
    channel_count: int
    element_size_bytes: int
    initial_kernel: spy.ComputeKernel
    final_kernel: spy.ComputeKernel
    buffers: list[spy.Buffer] | None = None
    max_tile_count: int = 0


class ParallelReducer:
    """Reusable GPU parallel reduction for float texture sums.

    This class keeps shader programs, kernels, and temporary buffers alive
    across calls to avoid repeated setup overhead.
    """

    def __init__(self, device: spy.Device) -> None:
        self.device = device
        self._contexts: dict[int, _ReductionContext] = {}

    @staticmethod
    def _tile_layout_for_resolution(resolution: tuple[int, int]) -> _TileLayout:
        return _TileLayout(
            width=(resolution[0] + 31) // 32,
            height=(resolution[1] + 31) // 32,
        )

    def _create_context(self, channel_count: int) -> _ReductionContext:
        additional_source = f"export static const int CHANNELS = {channel_count};"
        # In Slangpy 0.38.1, loading from file path is more robust than module name lookup.
        initial_program = self.device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["initialPass"],
            additional_source=additional_source,
        )
        final_program = self.device.load_program(
            module_name=REDUCTION_SHADER_PATH.as_posix(),
            entry_point_names=["finalPass"],
            additional_source=additional_source,
        )

        return _ReductionContext(
            channel_count=channel_count,
            element_size_bytes=channel_count * 4,
            initial_kernel=self.device.create_compute_kernel(initial_program),
            final_kernel=self.device.create_compute_kernel(final_program),
        )

    def _get_context(self, channel_count: int) -> _ReductionContext:
        context = self._contexts.get(channel_count)
        if context is None:
            context = self._create_context(channel_count)
            self._contexts[channel_count] = context
        self._active_channel_count = channel_count
        return context

    def _ensure_buffers(self, *, context: _ReductionContext, tile_count: int) -> None:
        if context.buffers is not None and tile_count <= context.max_tile_count:
            return

        level0_count = max(1, tile_count)
        level1_count = max(1, (level0_count + 1023) // 1024)

        context.buffers = [
            self.device.create_buffer(
                element_count=level0_count,
                struct_size=context.element_size_bytes,
                usage=spy.BufferUsage.unordered_access,
            ),
            self.device.create_buffer(
                element_count=level1_count,
                struct_size=context.element_size_bytes,
                usage=spy.BufferUsage.unordered_access,
            ),
        ]
        context.max_tile_count = tile_count

    def _validate_input_texture(self, input_texture: spy.Texture) -> spy.FormatInfo:
        if input_texture.type != spy.TextureType.texture_2d:
            raise ValueError(
                f"ParallelReducer expects a 2D texture, got {input_texture.type!s}"
            )

        format_info = spy.get_format_info(input_texture.format)
        if format_info.channel_count <= 0:
            raise ValueError(
                "Unsupported texture format channel count for reduction: "
                f"{format_info.name} (channel_count={format_info.channel_count})"
            )

        if format_info.is_depth or format_info.is_stencil or format_info.is_compressed:
            raise ValueError(
                "Unsupported texture format for reduction: "
                f"{format_info.name} (depth/stencil/compressed formats are not supported)"
            )

        if format_info.type not in (
            spy.FormatType.float,
            spy.FormatType.unorm,
            spy.FormatType.unorm_srgb,
        ):
            raise ValueError(
                "Unsupported texture format type for float reduction: "
                f"{format_info.name} ({format_info.type})"
            )

        return format_info

    def reduce_texture_sum(self, input_texture: spy.Texture) -> np.ndarray:
        """Return sum over all pixels as float32 for each channel."""
        format_info = self._validate_input_texture(input_texture)
        channel_count = format_info.channel_count
        context = self._get_context(channel_count)

        resolution = (input_texture.width, input_texture.height)
        tiles = self._tile_layout_for_resolution(resolution)
        self._ensure_buffers(context=context, tile_count=tiles.tile_count)

        assert context.buffers is not None

        # Dispatch the initial reduction pass that reads from the texture and writes to level 0 buffer.
        context.initial_kernel.dispatch(
            thread_count=[resolution[0], resolution[1], 1],
            gResolution=[resolution[0], resolution[1]],
            gNumTiles=[tiles.width, tiles.height],
            gInput=input_texture,
            gResult=context.buffers[0],
        )

        elems = tiles.tile_count
        buffer_idx = 0

        # Dispatch subsequent reduction passes that read from the previous level buffer and write to the other buffer,
        # ping-ponging until we have a single output element. Each iteration reduces by a factor of 1024.
        while elems > 1:
            context.final_kernel.dispatch(
                thread_count=[elems, 1, 1],
                gElems=elems,
                gInput=context.buffers[buffer_idx],
                gResult=context.buffers[1 - buffer_idx],
            )
            buffer_idx = 1 - buffer_idx
            elems = (elems + 1023) // 1024

        # TODO: This reads back the entire buffer, which is overkill since we only need the first element.
        # We could optimize this by using a staging buffer or similar approach to read back just the first element.
        reduced_np = (
            context.buffers[buffer_idx]
            .to_numpy()
            .view(np.float32)
            .reshape(-1, channel_count)
        )
        return reduced_np[0].copy()
