"""Tests for src/lut_buffer.

Covers:
- LUTGeometry sanity (strides, dtype, type name)
- npz save/load roundtrip
- GPU upload/download roundtrip for BufferLUT / LerpBufferLUT / FillableBufferLUT
- GPU fill via Slang shader matches analytic target
- LerpBufferLUT GPU lookup matches CPU reference
- FillableBufferLUT -> Lerp/Buffer view share the same GPU buffer
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy
from slangpy.experimental.gridarg import grid

from common import create_spy_device
from lut_buffer import (
    BufferLUT,
    FillableBufferLUT,
    LerpBufferLUT,
    LUTGeometry,
    Mapping,
    SHADER_DIR,
    cell_centers_normalized,
)
from lut_buffer.buffer_lut import _lerp_cpu

SAMPLE_SHADER = (
    Path(__file__).parent.parent
    / "samples"
    / "lut_buffer"
    / "shaders"
    / "sample_lookup.slang"
)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python tests (no GPU)
# ─────────────────────────────────────────────────────────────────────────────


def test_geometry_strides_and_shape():
    g = LUTGeometry(resolutions=[4, 5, 6], output_dim=3)
    assert g.input_dim == 3
    assert g.n_cells == 120
    assert g.n_elems == 360
    # C-order, OUT innermost: strides[-1] = OUT, strides[d] = strides[d+1]*R[d+1]
    assert g.strides == [5 * 6 * 3, 6 * 3, 3]
    assert g.data_shape() == (4, 5, 6, 3)
    assert g.slang_type_name("BufferLUT") == "BufferLUT<float, 3, 3>"


def test_geometry_dtype_half():
    g = LUTGeometry(resolutions=[2], output_dim=1, dtype=spy.DataType.float16)
    assert g.dtype_size == 2
    assert g.np_dtype == np.float16
    assert g.slang_type_name("BufferLUT") == "BufferLUT<half, 1, 1>"


def test_npz_roundtrip(tmp_path: Path):
    from lut_buffer import npz_load, npz_save

    g = LUTGeometry(resolutions=[3, 4], output_dim=2)
    data = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    path = tmp_path / "x.npz"
    npz_save(path, g, data)
    g2, data2, m = npz_load(path)
    assert m is None
    assert g2.resolutions == g.resolutions
    assert g2.output_dim == g.output_dim
    assert g2.dtype == g.dtype
    np.testing.assert_array_equal(data, data2)


def test_mapping_roundtrip():
    m = Mapping.from_domain([(-2.0, 2.0), (0.0, 10.0)], clamp=True)
    world = np.array([[0.0, 5.0], [2.0, 10.0], [-2.0, 0.0]], dtype=np.float32)
    norm = m.map(world)
    np.testing.assert_allclose(norm, [[0.5, 0.5], [1.0, 1.0], [0.0, 0.0]], atol=1e-6)
    back = m.reverse(norm)
    np.testing.assert_allclose(back, world, atol=1e-6)
    bound = m.get_this()
    np.testing.assert_allclose(bound["scale"], [0.25, 0.1], atol=1e-6)
    np.testing.assert_allclose(bound["offset"], [-2.0, 0.0], atol=1e-6)
    assert bound["clamp_enabled"] == 1


def test_lerp_cpu_reference_endpoints():
    # Place known values at every cell; check center sampling returns them.
    g = LUTGeometry(resolutions=[4, 4], output_dim=1)
    data = np.arange(16, dtype=np.float32).reshape(4, 4, 1)
    centers = cell_centers_normalized(g)
    out = _lerp_cpu(data, g, centers).reshape(4, 4, 1)
    np.testing.assert_allclose(out, data, atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# GPU tests
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(
            include_paths=[SHADER_DIR, SAMPLE_SHADER.parent],
            enable_debug_layers=False,
        )
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device: {exc}")


@pytest.fixture(scope="module")
def module(device: spy.Device):
    return spy.Module.load_from_file(device, SAMPLE_SHADER.as_posix())


def test_buffer_upload_download_roundtrip(device):
    g = LUTGeometry(resolutions=[5, 7], output_dim=3)
    data = np.random.default_rng(1).random(g.data_shape(), dtype=np.float32)
    b = BufferLUT(device, g, data)
    np.testing.assert_allclose(b.download(), data, atol=0)


def test_save_load_roundtrip_through_gpu(device, tmp_path: Path):
    g = LUTGeometry(resolutions=[2, 3, 4], output_dim=2)
    data = np.random.default_rng(2).random(g.data_shape(), dtype=np.float32)
    src = LerpBufferLUT(device, g, data)
    path = tmp_path / "lut.npz"
    src.save(path)
    dst, _ = LerpBufferLUT.load(device, path)
    np.testing.assert_allclose(dst.download(), data, atol=0)


def test_fillable_to_views_share_buffer(device):
    g = LUTGeometry(resolutions=[3, 3], output_dim=1)
    f = FillableBufferLUT(device, g)
    arr = np.arange(9, dtype=np.float32).reshape(3, 3, 1)
    f.data.copy_from_numpy(arr.reshape(-1))
    view_b = f.to_buffer_lut()
    view_l = f.to_lerp_buffer_lut()
    np.testing.assert_array_equal(view_b.download(), arr)
    np.testing.assert_array_equal(view_l.download(), arr)


def test_gpu_fill_matches_target(device, module):
    g = LUTGeometry(resolutions=[64, 64], output_dim=3)
    mapping = Mapping.from_domain([(-1.0, 1.0), (-1.0, 1.0)], clamp=True)
    f = FillableBufferLUT(device, g)
    module["fill_example"](f, mapping, idx=grid((g.n_cells,)))

    centers_norm = cell_centers_normalized(g)
    world = mapping.reverse(centers_norm)
    pi = np.pi
    expected = np.stack(
        [
            np.sin(pi * world[:, 0]) * 0.5 + 0.5,
            np.cos(pi * world[:, 1]) * 0.5 + 0.5,
            np.exp(-(world[:, 0] ** 2 + world[:, 1] ** 2)),
        ],
        axis=1,
    ).astype(np.float32)

    got = f.download().reshape(g.n_cells, g.output_dim)
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_gpu_lerp_matches_cpu_reference(device, module):
    g = LUTGeometry(resolutions=[16, 16], output_dim=3)
    rng = np.random.default_rng(3)
    data = rng.random(g.data_shape(), dtype=np.float32)
    lerp = LerpBufferLUT(device, g, data)

    N = 256
    uv = rng.random((N, 2), dtype=np.float32)
    uv_buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(N,))
    uv_buf.copy_from_numpy(uv)
    gpu = module["lookup_test_lerp"](lerp, uv_buf, _result=np.ndarray)
    gpu = np.asarray(gpu, dtype=np.float32).reshape(N, 3)
    cpu = _lerp_cpu(data, g, uv)
    np.testing.assert_allclose(gpu, cpu, atol=1e-5)


def test_gpu_nearest_matches_cell(device, module):
    # For nearest BufferLUT, sampling the cell-center coord must return that cell's stored value.
    g = LUTGeometry(resolutions=[8, 8], output_dim=3)
    rng = np.random.default_rng(4)
    data = rng.random(g.data_shape(), dtype=np.float32)
    bl = BufferLUT(device, g, data)
    centers = cell_centers_normalized(g).astype(np.float32)  # (n_cells, 2)
    uv_buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(centers.shape[0],))
    uv_buf.copy_from_numpy(centers)
    gpu = module["lookup_test_buffer"](bl, uv_buf, _result=np.ndarray)
    gpu = np.asarray(gpu, dtype=np.float32).reshape(g.n_cells, 3)
    expected = data.reshape(g.n_cells, 3)
    np.testing.assert_allclose(gpu, expected, atol=0)
