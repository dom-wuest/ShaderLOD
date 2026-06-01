from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import slangpy as spy

from .GpuProfiler import COLOR_DATASET, GpuProfiler
from .TextureValidation import validate_texture_for_float_ops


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

    def __init__(
        self,
        device: spy.Device,
        *,
        profiler: Optional[GpuProfiler] = None,
    ) -> None:
        """Construct a reusable reducer.

        ``profiler`` is optional purely for convenience at call sites that
        don't already have one (tests, samples). When omitted, a default
        markers-only profiler is created internally so the rest of the class
        can use it unconditionally — there is no "no-profiler" code path.
        """
        self.device = device
        self.profiler = (
            profiler
            if profiler is not None
            else GpuProfiler(device, timestamps_enabled=False)
        )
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
        return context

    def _ensure_buffers(
        self,
        *,
        context: _ReductionContext,
        tile_count: int,
        level0_count: int | None = None,
    ) -> None:
        if context.buffers is not None and tile_count <= context.max_tile_count:
            return

        level0_count = max(1, tile_count if level0_count is None else level0_count)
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
        return validate_texture_for_float_ops(
            texture=input_texture,
            owner_name="ParallelReducer",
        )

    def reduce_texture_sum(self, input_texture: spy.Texture) -> np.ndarray:
        """Return sum over all pixels as float32 for each channel."""
        format_info = self._validate_input_texture(input_texture)
        channel_count = format_info.channel_count
        context = self._get_context(channel_count)

        resolution = (input_texture.width, input_texture.height)
        tiles = self._tile_layout_for_resolution(resolution)
        self._ensure_buffers(context=context, tile_count=tiles.tile_count)

        assert context.buffers is not None

        cmd = self.device.create_command_encoder()
        with self.profiler.region(cmd, "reduction_texture_sum", color=COLOR_DATASET):
            # Initial pass reads the texture and writes to level 0 buffer.
            context.initial_kernel.dispatch(
                thread_count=spy.uint3(resolution[0], resolution[1], 1),
                command_encoder=cmd,
                gResolution=[resolution[0], resolution[1]],
                gNumTiles=[tiles.width, tiles.height],
                gInput=input_texture,
                gResult=context.buffers[0],
            )

            elems = tiles.tile_count
            buffer_idx = 0

            # Subsequent passes ping-pong between the level buffers until a
            # single element remains. Each iteration reduces by 1024x.
            while elems > 1:
                context.final_kernel.dispatch(
                    thread_count=spy.uint3(elems, 1, 1),
                    command_encoder=cmd,
                    gElems=elems,
                    gInput=context.buffers[buffer_idx],
                    gResult=context.buffers[1 - buffer_idx],
                )
                buffer_idx = 1 - buffer_idx
                elems = (elems + 1023) // 1024
        self.device.submit_command_buffer(cmd.finish())

        # TODO: This reads back the entire buffer, which is overkill since we only need the first element.
        # We could optimize this by using a staging buffer or similar approach to read back just the first element.
        reduced_np = (
            context.buffers[buffer_idx]
            .to_numpy()
            .view(np.float32)
            .reshape(-1, channel_count)
        )
        return reduced_np[0].copy()

    def reduce_buffer_sum(
        self, input_buffer: spy.NDBuffer, count: int | None = None
    ) -> np.ndarray:
        """Return sum over the first `count` elements of a 1-D float NDBuffer as float32.

        If `count` is None, all elements are summed.
        """
        if input_buffer.dtype.name != "float":
            raise ValueError(
                f"reduce_buffer_sum requires a float NDBuffer, got dtype "
                f"{input_buffer.dtype.name!r}"
            )
        if len(input_buffer.shape) != 1:
            raise ValueError(
                f"reduce_buffer_sum requires a 1-D NDBuffer, got shape "
                f"{input_buffer.shape}"
            )

        buffer_size = int(input_buffer.shape[0])
        if count is None:
            elems = buffer_size
        else:
            if count <= 0 or count > buffer_size:
                raise ValueError(
                    f"reduce_buffer_sum count must satisfy 0 < count <= "
                    f"{buffer_size}, got {count}"
                )
            elems = int(count)

        channel_count = 1
        context = self._get_context(channel_count)
        # Size the ping-pong buffers to hold the first-pass output (ceil(N/1024)).
        # Subsequent passes shrink by 1024x each, so this is always sufficient.
        level0_count = max(1, (elems + 1023) // 1024)
        self._ensure_buffers(
            context=context, tile_count=level0_count, level0_count=level0_count
        )

        assert context.buffers is not None

        cmd = self.device.create_command_encoder()
        with self.profiler.region(cmd, "reduction_buffer_sum", color=COLOR_DATASET):
            # First pass: reduce user buffer into our level-0 ping-pong buffer.
            context.final_kernel.dispatch(
                thread_count=spy.uint3(elems, 1, 1),
                command_encoder=cmd,
                gElems=elems,
                gInput=input_buffer.storage,
                gResult=context.buffers[0],
            )
            elems = (elems + 1023) // 1024
            buffer_idx = 0

            while elems > 1:
                context.final_kernel.dispatch(
                    thread_count=spy.uint3(elems, 1, 1),
                    command_encoder=cmd,
                    gElems=elems,
                    gInput=context.buffers[buffer_idx],
                    gResult=context.buffers[1 - buffer_idx],
                )
                buffer_idx = 1 - buffer_idx
                elems = (elems + 1023) // 1024
        self.device.submit_command_buffer(cmd.finish())

        reduced_np = (
            context.buffers[buffer_idx]
            .to_numpy()
            .view(np.float32)
            .reshape(-1, channel_count)
        )
        return reduced_np[0].copy()
