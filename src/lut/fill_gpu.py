from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import slangpy as spy
from slangpy.experimental.gridarg import grid

from lut.buffer import LUTBuffer, LUTBufferConfig

SHADER_DIR = Path(__file__).parent / "shaders"


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_coord_buf(
    device: spy.Device, module, cfg: LUTBufferConfig, coords: np.ndarray
):
    """Return an NDBuffer (or plain numpy array) for the cell-centre coords.

    slangpy dispatches one thread per element of the first argument.
    For 1-D input a plain float32 numpy array is sufficient; higher dims
    need a typed NDBuffer so slangpy sees the correct struct layout.
    """
    N = coords.shape[0]
    if cfg.input_dim == 1:
        return coords[:, 0]  # (N,) float32 – slangpy treats as scalar float
    if cfg.input_dim == 2:
        buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(N,))
        buf.copy_from_numpy(coords)
        return buf
    if cfg.input_dim == 3:
        buf = spy.NDBuffer(device, module.float3.as_struct(), shape=(N,))
        buf.copy_from_numpy(coords)
        return buf
    if cfg.input_dim == 4:
        buf = spy.NDBuffer(device, module.float4.as_struct(), shape=(N,))
        buf.copy_from_numpy(coords)
        return buf
    if cfg.input_dim == 5:
        buf = spy.NDBuffer(device, module.Query5D.as_struct(), shape=(N,))
        buf.copy_from_numpy(coords)
        return buf
    # 6-D: use Query6D struct defined in lut_sample_texture.slang
    buf = spy.NDBuffer(device, module.Query6D.as_struct(), shape=(N,))
    buf.copy_from_numpy(coords)
    return buf


def _raw_to_data(raw: np.ndarray, cfg: LUTBufferConfig) -> np.ndarray:
    """Reshape slangpy result (N, K) → (*resolutions, output_dim) float32."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    return raw.reshape(*cfg.resolutions, cfg.output_dim)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


def fill_from_target(
    cfg: LUTBufferConfig,
    device: spy.Device,
    module,
    fn_name: str,
    **kwargs,
) -> LUTBuffer:
    """Fill a LUTBuffer by evaluating a vectorised Slang target function.

    The Slang function must have the signature::

        float[N] fn_name(float[M] coord, <uniforms...>)

    where N = cfg.output_dim (1-4) and M = cfg.input_dim (1-5).
    slangpy vectorises the call over all N_cells grid cells automatically.

    For output_dim > 4 use :func:`fill_from_target_buffered`.

    Args:
        cfg:     LUT geometry.
        device:  SlangPy device.
        module:  Loaded SlangPy module containing *fn_name*.
        fn_name: Name of the Slang function.
        **kwargs: Extra uniform values forwarded to the shader.

    Returns:
        LUTBuffer with data shape (*cfg.resolutions, cfg.output_dim).
    """
    coords = cfg.cell_centers()  # (N_cells, input_dim)
    coord_buf = _make_coord_buf(device, module, cfg, coords)

    raw = module[fn_name](coord_buf, **kwargs, _result=np.ndarray)
    return LUTBuffer(data=_raw_to_data(raw, cfg), config=cfg)


def fill_from_target_buffered(
    cfg: LUTBufferConfig,
    device: spy.Device,
    module,
    fn_name: str,
    **kwargs,
) -> LUTBuffer:
    """Fill a LUTBuffer using explicit flat float buffers (any output_dim).

    The Slang function must have the signature::

        void fn_name(int idx,
                     StructuredBuffer<float>   in_coords,
                     RWStructuredBuffer<float> out_data,
                     <uniforms...>)

    where:
      * ``in_coords[i * input_dim + d]``  = coordinate d of cell i
      * ``out_data [i * output_dim + k]`` = output channel k of cell i

    Dispatched with ``idx = grid((N_cells,))``.

    Args:
        cfg:     LUT geometry (supports any output_dim).
        device:  SlangPy device.
        module:  Loaded SlangPy module containing *fn_name*.
        fn_name: Name of the Slang function.
        **kwargs: Extra uniform values forwarded to the shader.

    Returns:
        LUTBuffer with data shape (*cfg.resolutions, cfg.output_dim).
    """
    N_cells = cfg.n_cells
    coords = cfg.cell_centers()  # (N_cells, input_dim)
    flat_coords = coords.flatten(order="C").astype(np.float32)  # (N*D,)

    scalar_t = module.float.as_struct()

    # Wrap coords in NDBuffer so slangpy treats it as a raw buffer,
    # not as a per-element dispatch argument (which would expect shape (N_cells,)).
    coord_buf = spy.NDBuffer(device, scalar_t, shape=(N_cells * cfg.input_dim,))
    coord_buf.copy_from_numpy(flat_coords)

    out_buf = spy.NDBuffer(device, scalar_t, shape=(N_cells * cfg.output_dim,))

    module[fn_name](
        idx=grid((N_cells,)),
        in_coords=coord_buf,
        out_data=out_buf,
        **kwargs,
    )

    data = out_buf.to_numpy().reshape(*cfg.resolutions, cfg.output_dim)
    return LUTBuffer(data=data.astype(np.float32), config=cfg)
