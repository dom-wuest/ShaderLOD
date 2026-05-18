from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy


SHADER_DIR = Path(__file__).parent / "shaders"


def _dtype_label(dtype: spy.DataType) -> str:
    if dtype == spy.DataType.float32:
        return "float32"
    if dtype == spy.DataType.float16:
        return "float16"
    raise ValueError(f"Unsupported dtype: {dtype}")


def _dtype_from_label(label: str) -> spy.DataType:
    if label == "float32":
        return spy.DataType.float32
    if label == "float16":
        return spy.DataType.float16
    raise ValueError(f"Unsupported dtype label: {label}")


def _slang_scalar(dtype: spy.DataType) -> str:
    return "float" if dtype == spy.DataType.float32 else "half"


@dataclass
class LUTGeometry:
    """Geometry + element type for a buffer-backed LUT.

    resolutions: list[int], length = input_dim (IN). Per-dim cell counts.
    output_dim:  number of stored channels per cell (OUT).
    dtype:       element scalar type (float32 or float16).

    Layout is C-order with OUT as the innermost (fastest) axis. `strides`
    are returned in element units and already include the OUT factor, so
    they can be added directly when computing a flat element index.
    """

    resolutions: list[int]
    output_dim: int
    dtype: spy.DataType = spy.DataType.float32

    def __post_init__(self) -> None:
        if not self.resolutions:
            raise ValueError("resolutions must be non-empty")
        if self.input_dim > 6:
            # Soft cap: nothing in the shaders prevents higher IN, but the
            # plan + samples only target up to 6D.
            pass
        if self.output_dim < 1:
            raise ValueError("output_dim must be >= 1")
        for r in self.resolutions:
            if r < 1:
                raise ValueError(f"resolution entries must be >= 1, got {r}")
        if self.n_cells > 2**32 - 1:
            raise ValueError(f"n_cells={self.n_cells} exceeds uint32 fill index range")
        if self.dtype not in (spy.DataType.float32, spy.DataType.float16):
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    @property
    def input_dim(self) -> int:
        return len(self.resolutions)

    @property
    def n_cells(self) -> int:
        n = 1
        for r in self.resolutions:
            n *= r
        return n

    @property
    def n_elems(self) -> int:
        return self.n_cells * self.output_dim

    @property
    def dtype_size(self) -> int:
        return 2 if self.dtype == spy.DataType.float16 else 4

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(
            np.float16 if self.dtype == spy.DataType.float16 else np.float32
        )

    @property
    def dtype_label(self) -> str:
        return _dtype_label(self.dtype)

    @property
    def strides(self) -> list[int]:
        """Per-dim element strides (C-order), including the OUT factor."""
        IN = self.input_dim
        OUT = self.output_dim
        s = [0] * IN
        s[IN - 1] = OUT
        for d in range(IN - 2, -1, -1):
            s[d] = s[d + 1] * self.resolutions[d + 1]
        return s

    def slang_type_name(self, struct: str) -> str:
        """Return e.g. ``BufferLUT<float, 3, 2>``."""
        return f"{struct}<{_slang_scalar(self.dtype)}, {self.output_dim}, {self.input_dim}>"

    def data_shape(self) -> tuple[int, ...]:
        return tuple(self.resolutions) + (self.output_dim,)


def npz_save(
    path: str | Path,
    geom: LUTGeometry,
    data: np.ndarray,
    mapping_scale: np.ndarray | list[float] | None = None,
    mapping_offset: np.ndarray | list[float] | None = None,
    mapping_clamp: bool | None = None,
) -> None:
    """Persist a LUT array + geometry (and optional Mapping) to a .npz file."""
    path = Path(path)
    expected = geom.data_shape()
    if data.shape != expected:
        raise ValueError(f"Expected data shape {expected}, got {data.shape}")
    payload: dict[str, np.ndarray] = {
        "data": data.astype(geom.np_dtype),
        "resolutions": np.array(geom.resolutions, dtype=np.int64),
        "output_dim": np.array(geom.output_dim, dtype=np.int64),
        "dtype": np.array(geom.dtype_label),
    }
    if mapping_scale is not None:
        payload["mapping_scale"] = np.asarray(mapping_scale, dtype=np.float32)
        payload["mapping_offset"] = np.asarray(mapping_offset, dtype=np.float32)
        payload["mapping_clamp"] = np.array(1 if mapping_clamp else 0, dtype=np.int64)
    np.savez_compressed(path, **payload)


def npz_load(path: str | Path) -> tuple[LUTGeometry, np.ndarray, dict[str, Any] | None]:
    npz = np.load(path, allow_pickle=False)
    geom = LUTGeometry(
        resolutions=list(int(r) for r in npz["resolutions"].tolist()),
        output_dim=int(npz["output_dim"]),
        dtype=_dtype_from_label(str(npz["dtype"].item())),
    )
    arr = npz["data"]
    if arr.dtype != geom.np_dtype:
        arr = arr.astype(geom.np_dtype)
    expected = geom.data_shape()
    if arr.shape != expected:
        raise ValueError(f"Stored data shape {arr.shape} != expected {expected}")
    mapping = None
    if "mapping_scale" in npz.files:
        mapping = {
            "scale": npz["mapping_scale"].astype(np.float32).tolist(),
            "offset": npz["mapping_offset"].astype(np.float32).tolist(),
            "clamp": bool(int(npz["mapping_clamp"])),
        }
    return geom, arr, mapping


def size_bytes(geom: LUTGeometry) -> int:
    """LUT storage size in bytes (n_cells * output_dim * dtype_size)."""
    return geom.n_elems * geom.dtype_size
