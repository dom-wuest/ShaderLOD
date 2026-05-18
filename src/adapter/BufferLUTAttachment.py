"""Render attachment binding a buffer-backed LUT + Mapping to a fragment shader.

Expected shader globals (emitted by ``shader_parsing.generator.generate_lut_inference``):

    StructuredBuffer<T>  g_lut_data;
    int                  g_lut_resolutions[IN];
    int                  g_lut_strides[IN];
    int                  g_lut_n_cells;
    float                g_map_scale[IN];
    float                g_map_offset[IN];
    int                  g_map_clamp;

The inference shader constructs ``BufferLUT``/``LerpBufferLUT`` and ``Mapping``
locally using their ``__init`` constructors over these globals.
"""

from __future__ import annotations

import slangpy as spy

from adapter.RenderAttachment import RenderAttachment
from lut_buffer.buffer_lut import _BufferLUTBase
from lut_buffer.mapping import Mapping


_REQUIRED_FIELDS = (
    "g_lut_data",
    "g_lut_resolutions",
    "g_lut_strides",
    "g_lut_n_cells",
    "g_map_scale",
    "g_map_offset",
    "g_map_clamp",
)


def _set_array(cursor: spy.ShaderCursor, name: str, values: list) -> None:
    """Best-effort write into a fixed-size shader-array global.

    slangpy can bind a Python list directly in most cases; if that fails for
    a particular type/version we fall back to per-index writes.
    """
    try:
        cursor[name] = values
        return
    except Exception:
        pass
    sub = cursor[name]
    for i, v in enumerate(values):
        sub[i] = v


class BufferLUTAttachment(RenderAttachment):
    """Bind a buffer-backed LUT + Mapping into a fragment shader."""

    def __init__(self, lut: _BufferLUTBase, mapping: Mapping) -> None:
        self.lut = lut
        self.mapping = mapping

    def attach(self, cursor: spy.ShaderCursor) -> None:
        missing = [f for f in _REQUIRED_FIELDS if not cursor.has_field(f)]
        if missing:
            raise ValueError(
                f"Shader cursor is missing required LUT globals: {missing}. "
                "Was the inference shader produced by generate_lut_inference?"
            )

        geom = self.lut.geom
        cursor["g_lut_data"] = self.lut.data
        _set_array(cursor, "g_lut_resolutions", list(geom.resolutions))
        _set_array(cursor, "g_lut_strides", list(geom.strides))
        cursor["g_lut_n_cells"] = int(geom.n_cells)

        _set_array(cursor, "g_map_scale", list(self.mapping.scale))
        _set_array(cursor, "g_map_offset", list(self.mapping.offset))
        cursor["g_map_clamp"] = 1 if self.mapping.clamp else 0
