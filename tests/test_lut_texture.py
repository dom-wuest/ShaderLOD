"""Test 3: Upload LUTBuffer to LUTTexture and sample it on GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from lut import LUTBuffer, LUTBufferConfig, LUTTexture, SHADER_DIR

_SAMPLE_SHADER = SHADER_DIR / "lut_sample_texture.slang"

# float16 has ~3 decimal digits; this tolerance covers conversion error.
_F16_ATOL = 2e-3


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(
            include_paths=[SHADER_DIR],
            enable_debug_layers=False,
        )
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device: {exc}")


@pytest.fixture(scope="module")
def samp_mod(device: spy.Device):
    return spy.Module.load_from_file(device, _SAMPLE_SHADER.as_posix())


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _cell_center_uvs_1d(res: int) -> np.ndarray:
    """UV coordinates for all cell centres of a 1-D LUT."""
    return (np.arange(res, dtype=np.float32) + 0.5) / res


def _cell_center_uvs_2d(res0: int, res1: int) -> np.ndarray:
    """UV coordinates for all cell centres of a 2-D LUT, shape (N, 2)."""
    u = (np.arange(res0, dtype=np.float32) + 0.5) / res0
    v = (np.arange(res1, dtype=np.float32) + 0.5) / res1
    ug, vg = np.meshgrid(u, v, indexing="ij")
    return np.stack([ug.ravel(), vg.ravel()], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_1d_single_channel(device, samp_mod):
    """1-D LUT, output_dim=1: cell-centre nearest samples must round-trip."""
    res = 64
    cfg = LUTBufferConfig(
        input_dim=1, output_dim=1, resolutions=[res], in_domain=[(0.0, 1.0)]
    )
    # Simple ramp
    centers_1d = ((np.arange(res, dtype=np.float32) + 0.5) / res).reshape(res, 1)
    buf = LUTBuffer(data=centers_1d, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_center_uvs_1d(res)
    result = lut_tex.sample(samp_mod, uvs, linear=False)  # (res, 1)

    assert result.shape == (res, 1)
    np.testing.assert_allclose(result, centers_1d, atol=_F16_ATOL)


def test_upload_1d_four_channels(device, samp_mod):
    """1-D LUT, output_dim=4: all channels round-trip."""
    res = 32
    cfg = LUTBufferConfig(
        input_dim=1, output_dim=4, resolutions=[res], in_domain=[(0.0, 1.0)]
    )
    rng = np.random.default_rng(0)
    data = rng.random((res, 4)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_center_uvs_1d(res)
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (res, 4)
    np.testing.assert_allclose(result, data, atol=_F16_ATOL)


def test_upload_2d_single_channel(device, samp_mod):
    """2-D LUT, output_dim=1: cell-centre nearest samples must round-trip."""
    res0, res1 = 16, 24
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[res0, res1],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    rng = np.random.default_rng(1)
    data = rng.random((res0, res1, 1)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_center_uvs_2d(res0, res1)  # (res0*res1, 2)
    result = lut_tex.sample(samp_mod, uvs, linear=False)  # (N, 1)

    assert result.shape == (res0 * res1, 1)
    gt = data.reshape(-1, 1)
    np.testing.assert_allclose(result, gt, atol=_F16_ATOL)


def test_upload_2d_four_channels(device, samp_mod):
    """2-D LUT, output_dim=4: all channels round-trip."""
    res0, res1 = 16, 16
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=4,
        resolutions=[res0, res1],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    rng = np.random.default_rng(2)
    data = rng.random((res0, res1, 4)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_center_uvs_2d(res0, res1)
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (res0 * res1, 4)
    gt = data.reshape(-1, 4)
    np.testing.assert_allclose(result, gt, atol=_F16_ATOL)


def test_output_dim_5_works(device):
    """LUTTexture now supports output_dim > 4 via multiple textures."""
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=5,
        resolutions=[8],
        in_domain=[(0.0, 1.0)],
    )
    data = np.zeros((8, 5), dtype=np.float32)
    buf = LUTBuffer(data=data, config=cfg)
    lut_tex = LUTTexture(device, buf)
    assert len(lut_tex.textures) == 2


def test_input_dim_3_works(device):
    """LUTTexture now supports input_dim 3 (Texture3D)."""
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=1,
        resolutions=[4, 4, 4],
        in_domain=[(0.0, 1.0)] * 3,
    )
    data = np.zeros((4, 4, 4, 1), dtype=np.float32)
    buf = LUTBuffer(data=data, config=cfg)
    lut_tex = LUTTexture(device, buf)
    assert len(lut_tex.textures) == 1
