"""End-to-end sample for src/lut_buffer.

What this does:
  1) Allocate a 2D FillableBufferLUT<float, 3, 2> with a world-space domain.
  2) Fill it on the GPU via `fill_example` using a Mapping<2>.
  3) Save the contents to .npz, reload into a fresh LerpBufferLUT.
  4) Sample the lerp variant on the GPU at random uvs and compare against the
     analytic target function.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import slangpy as spy
from slangpy.experimental.gridarg import grid

from common import create_spy_device
from lut_buffer import (
    FillableBufferLUT,
    LUTGeometry,
    LerpBufferLUT,
    Mapping,
    SHADER_DIR,
)

SAMPLE_DIR = Path(__file__).parent
SAMPLE_SHADER = SAMPLE_DIR / "shaders" / "sample_lookup.slang"


def _target_cpu(world: np.ndarray) -> np.ndarray:
    r2 = world[:, 0] ** 2 + world[:, 1] ** 2
    return np.stack(
        [
            np.sin(np.pi * world[:, 0]) * 0.5 + 0.5,
            np.cos(np.pi * world[:, 1]) * 0.5 + 0.5,
            np.exp(-r2),
        ],
        axis=1,
    ).astype(np.float32)


def main() -> None:
    device = create_spy_device(
        include_paths=[SHADER_DIR, SAMPLE_SHADER.parent],
        enable_debug_layers=False,
    )
    module = spy.Module.load_from_file(device, SAMPLE_SHADER.as_posix())

    geom = LUTGeometry(resolutions=[64, 64], output_dim=3, dtype=spy.DataType.float32)
    mapping = Mapping.from_domain([(-1.0, 1.0), (-1.0, 1.0)], clamp=True)

    fill_lut = FillableBufferLUT(device, geom)
    n_cells = geom.n_cells

    # One thread per cell; slangpy's grid arg supplies a uint idx ∈ [0, n_cells).
    module["fill_example"](fill_lut, mapping, idx=grid((n_cells,)))

    out_path = SAMPLE_DIR / "lut_demo.npz"
    fill_lut.save(out_path)
    print(f"Saved filled LUT → {out_path}")

    # Roundtrip into a Lerp variant.
    lerp = LerpBufferLUT.load(device, out_path)

    # Random sample on the GPU through the generic lookup_test entry point.
    rng = np.random.default_rng(0)
    N = 1024
    uv = rng.random((N, 2), dtype=np.float32)
    uv_buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(N,))
    uv_buf.copy_from_numpy(uv)
    gpu_out = module["lookup_test_lerp"](lerp, uv_buf, _result=np.ndarray)
    gpu_out = np.asarray(gpu_out, dtype=np.float32).reshape(N, 3)

    # Compare against analytic target (uv is the normalized coord; reverse to world).
    world = mapping.reverse(uv)
    cpu_out = _target_cpu(world)
    err = np.abs(gpu_out - cpu_out).max()
    print(f"Max |gpu_lerp - target| over {N} samples = {err:.5f}")

    # CPU lerp reference for an independent check of the Slang implementation.
    cpu_lerp = lerp.sample_cpu(uv)
    err2 = np.abs(gpu_out - cpu_lerp).max()
    print(f"Max |gpu_lerp - cpu_lerp_reference|        = {err2:.6f}")


if __name__ == "__main__":
    main()
