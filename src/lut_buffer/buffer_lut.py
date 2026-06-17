"""Buffer-backed LUTs (Python side).

Three classes wrap a single ``StructuredBuffer`` storing ``n_cells * output_dim``
scalars in C-order with the output channels as the innermost axis:

- ``BufferLUT`` — read-only, nearest-cell lookup.
- ``LerpBufferLUT`` — read-only, 2^IN-tap multilinear interpolation.
- ``FillableBufferLUT`` — RW; fill on GPU and convert to either read-only view.

All three share the same ``get_this()`` field layout and bind to the
matching Slang structs in ``shaders/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy

from .config import LUTGeometry, npz_load, npz_save
from .mapping import Mapping


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_buffer(
    device: spy.Device,
    geom: LUTGeometry,
    *,
    writable: bool,
    label: str,
) -> spy.Buffer:
    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.shared
    if writable:
        usage = usage | spy.BufferUsage.unordered_access
    return device.create_buffer(
        usage=usage,
        element_count=geom.n_elems,
        struct_size=geom.dtype_size,
        label=label,
    )


def _upload(buffer: spy.Buffer, data: np.ndarray, geom: LUTGeometry) -> None:
    flat = np.ascontiguousarray(data.astype(geom.np_dtype)).reshape(-1)
    if flat.size != geom.n_elems:
        raise ValueError(f"Expected {geom.n_elems} elems, got {flat.size}")
    buffer.copy_from_numpy(flat)


def _download(buffer: spy.Buffer, geom: LUTGeometry) -> np.ndarray:
    raw = buffer.to_numpy().view(geom.np_dtype)[: geom.n_elems]
    return raw.reshape(geom.data_shape())


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class _BufferLUTBase:
    """Common buffer-allocation/binding machinery."""

    _slang_struct: str = ""  # overridden by subclasses

    def __init__(
        self,
        device: spy.Device,
        geom: LUTGeometry,
        *,
        writable: bool,
        buffer: spy.Buffer | None = None,
        label: str | None = None,
    ) -> None:
        self.device = device
        self.geom = geom
        self._writable = writable
        if buffer is None:
            buffer = _make_buffer(
                device,
                geom,
                writable=writable,
                label=label or self.__class__.__name__,
            )
        self.data = buffer

    @property
    def type_name(self) -> str:
        return self.geom.slang_type_name(self._slang_struct)

    def get_this(self) -> dict[str, Any]:
        return {
            "data": self.data,
            "resolutions": list(self.geom.resolutions),
            "strides": list(self.geom.strides),
            "n_cells": int(self.geom.n_cells),
        }

    def download(self) -> np.ndarray:
        return _download(self.data, self.geom)

    def save(
        self,
        path: str | Path,
        mapping: Mapping | None = None,
        data: np.ndarray | None = None,
    ) -> None:
        if data is None:
            data = self.download()
        if mapping is None:
            npz_save(path, self.geom, data)
        else:
            npz_save(
                path,
                self.geom,
                data,
                mapping_scale=mapping.scale,
                mapping_offset=mapping.offset,
                mapping_clamp=mapping.clamp,
            )


# ---------------------------------------------------------------------------
# Read-only variants
# ---------------------------------------------------------------------------


class BufferLUT(_BufferLUTBase):
    _slang_struct = "BufferLUT"

    def __init__(
        self,
        device: spy.Device,
        geom: LUTGeometry,
        data: np.ndarray | None = None,
        *,
        buffer: spy.Buffer | None = None,
    ) -> None:
        super().__init__(device, geom, writable=False, buffer=buffer, label="BufferLUT")
        if data is not None:
            self.upload(data)

    def upload(self, data: np.ndarray) -> None:
        if data.shape != self.geom.data_shape():
            raise ValueError(
                f"Expected shape {self.geom.data_shape()}, got {data.shape}"
            )
        _upload(self.data, data, self.geom)

    @classmethod
    def load(
        cls, device: spy.Device, path: str | Path
    ) -> tuple["BufferLUT", Mapping | None]:
        geom, arr, m = npz_load(path)
        mapping = _mapping_from_payload(m)
        return cls(device, geom, arr), mapping


class LerpBufferLUT(_BufferLUTBase):
    _slang_struct = "LerpBufferLUT"

    def __init__(
        self,
        device: spy.Device,
        geom: LUTGeometry,
        data: np.ndarray | None = None,
        *,
        buffer: spy.Buffer | None = None,
    ) -> None:
        super().__init__(
            device, geom, writable=False, buffer=buffer, label="LerpBufferLUT"
        )
        if data is not None:
            self.upload(data)

    def upload(self, data: np.ndarray) -> None:
        if data.shape != self.geom.data_shape():
            raise ValueError(
                f"Expected shape {self.geom.data_shape()}, got {data.shape}"
            )
        _upload(self.data, data, self.geom)

    @classmethod
    def load(
        cls, device: spy.Device, path: str | Path
    ) -> tuple["LerpBufferLUT", Mapping | None]:
        geom, arr, m = npz_load(path)
        mapping = _mapping_from_payload(m)
        return cls(device, geom, arr), mapping

    # CPU reference (used by tests). Mirrors the Slang implementation.
    def sample_cpu(self, coords: np.ndarray) -> np.ndarray:
        data = self.download().astype(np.float32)  # (*R, OUT)
        return _lerp_cpu(data, self.geom, coords)


# ---------------------------------------------------------------------------
# Fillable (RW) variant
# ---------------------------------------------------------------------------


class FillableBufferLUT(_BufferLUTBase):
    _slang_struct = "FillableBufferLUT"

    def __init__(
        self,
        device: spy.Device,
        geom: LUTGeometry,
        *,
        buffer: spy.Buffer | None = None,
    ) -> None:
        super().__init__(
            device,
            geom,
            writable=True,
            buffer=buffer,
            label="FillableBufferLUT",
        )

    def to_buffer_lut(self) -> BufferLUT:
        return BufferLUT(self.device, self.geom, buffer=self.data)

    def to_lerp_buffer_lut(self) -> LerpBufferLUT:
        return LerpBufferLUT(self.device, self.geom, buffer=self.data)

    @classmethod
    def load(
        cls, device: spy.Device, path: str | Path
    ) -> tuple["FillableBufferLUT", Mapping | None]:
        geom, arr, m = npz_load(path)
        obj = cls(device, geom)
        _upload(obj.data, arr, geom)
        return obj, _mapping_from_payload(m)


# ---------------------------------------------------------------------------
# CPU reference for multilinear interp (used by tests)
# ---------------------------------------------------------------------------


def _lerp_cpu(data: np.ndarray, geom: LUTGeometry, coords: np.ndarray) -> np.ndarray:
    """Reference implementation matching Slang LerpBufferLUT.lookup.

    Args:
        data:   array of shape (*resolutions, OUT), float32.
        coords: (N, IN) coordinates in [0,1]^IN.

    Returns:
        (N, OUT) interpolated values.
    """
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim == 1:
        coords = coords[None, :]
    N, IN = coords.shape
    assert IN == geom.input_dim
    R = np.array(geom.resolutions, dtype=np.int64)
    OUT = geom.output_dim

    # Continuous index with cell-center shift.
    c = coords * R.astype(np.float32) - 0.5
    i0 = np.floor(c).astype(np.int64)
    f = (c - np.floor(c)).astype(np.float32)
    i0 = np.clip(i0, 0, R - 1)

    out = np.zeros((N, OUT), dtype=np.float32)
    corners = 1 << IN
    for k in range(corners):
        idx = np.empty((N, IN), dtype=np.int64)
        w = np.ones((N,), dtype=np.float32)
        for d in range(IN):
            hi = (k >> d) & 1
            idx[:, d] = np.clip(i0[:, d] + hi, 0, int(R[d]) - 1)
            w *= f[:, d] if hi else (1.0 - f[:, d])
        idx_tuple = tuple(idx[:, d] for d in range(IN))
        out += w[:, None] * data[idx_tuple]
    return out


def _mapping_from_payload(m: dict[str, Any] | None) -> Mapping | None:
    if m is None:
        return None
    return Mapping(scale=m["scale"], offset=m["offset"], clamp=m["clamp"])


def cell_centers_normalized(geom: LUTGeometry) -> np.ndarray:
    """Return (n_cells, IN) cell-center coords in [0,1]^IN, C-order."""
    grids = [
        (np.arange(r, dtype=np.float32) + 0.5) / float(r) for r in geom.resolutions
    ]
    mesh = np.meshgrid(*grids, indexing="ij")
    return np.stack([g.flatten(order="C") for g in mesh], axis=1)
