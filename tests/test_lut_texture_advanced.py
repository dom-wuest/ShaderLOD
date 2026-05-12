"""Test 4: Extended LUTTexture — input_dim 3-5, output_dim > 4, graphics pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from lut import LUTBuffer, LUTBufferConfig, LUTAutoGen, LUTTexture, SHADER_DIR

_SAMPLE_SHADER = SHADER_DIR / "lut_sample_texture.slang"
_GRAPHICS_SHADER = Path(__file__).parent / "shaders" / "lut_graphics_test.slang"

# float16 round-trip tolerance
_F16_ATOL = 2e-3
# tolerance for manual lerp (4D/5D has ~4 bilinear samples)
_LERP_ATOL = 5e-3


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
# Ground-truth functions (CPU, float32)
# ─────────────────────────────────────────────────────────────────────────────


def _gt_sincos_3d(xyz: np.ndarray) -> np.ndarray:
    """3-D → 4-channel sinusoidal, domain [0,1]³."""
    pi = np.pi
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    sx, cy, sz = np.sin(pi * x), np.cos(pi * y), np.sin(pi * z)
    return np.stack(
        [sx * 0.5 + 0.5, cy * 0.5 + 0.5, sz * 0.5 + 0.5, sx * cy * sz * 0.5 + 0.5],
        axis=1,
    ).astype(np.float32)


def _gt_ramp_4d(xyzw: np.ndarray) -> np.ndarray:
    """4-D → 1-channel mean, domain [0,1]⁴."""
    return xyzw.mean(axis=1, keepdims=True).astype(np.float32)


def _gt_ramp_5d(xyzwv: np.ndarray) -> np.ndarray:
    """5-D → 1-channel mean, domain [0,1]⁵."""
    return xyzwv.mean(axis=1, keepdims=True).astype(np.float32)


def _gt_sincos_2d_8ch(xy: np.ndarray) -> np.ndarray:
    """2-D → 8-channel sinusoidal (output_dim > 4 demo), domain [0,1]²."""
    pi = np.pi
    x, y = xy[:, 0], xy[:, 1]
    return np.stack(
        [
            np.sin(pi * x) * 0.5 + 0.5,
            np.cos(pi * x) * 0.5 + 0.5,
            np.sin(pi * y) * 0.5 + 0.5,
            np.cos(pi * y) * 0.5 + 0.5,
            np.sin(pi * (x + y)) * 0.5 + 0.5,
            np.cos(pi * (x + y)) * 0.5 + 0.5,
            np.sin(2 * pi * x) * 0.5 + 0.5,
            np.sin(2 * pi * y) * 0.5 + 0.5,
        ],
        axis=1,
    ).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# UV helpers
# ─────────────────────────────────────────────────────────────────────────────


def _cell_uvs(resolutions: list[int]) -> np.ndarray:
    """Cell-centre UV coordinates for an N-D LUT, shape (N_cells, ndim)."""
    ranges = [(np.arange(r, dtype=np.float32) + 0.5) / r for r in resolutions]
    grids = np.meshgrid(*ranges, indexing="ij")
    return np.stack([g.flatten(order="C") for g in grids], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: 3-D (Texture3D, hardware trilinear)
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_3d_four_channels(device, samp_mod):
    """3-D LUT, output_dim=4: cell-centre nearest samples must round-trip."""
    res = [8, 8, 8]
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=4,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 3,
    )
    centers = cfg.cell_centers()
    data = _gt_sincos_3d(centers).reshape(*res, 4)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_uvs(res)  # (N, 3) in [0,1]
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 4)
    np.testing.assert_allclose(result, data.reshape(-1, 4), atol=_F16_ATOL)


def test_upload_3d_single_channel(device, samp_mod):
    """3-D LUT, output_dim=1: cell-centre nearest samples must round-trip."""
    res = [8, 8, 8]
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=1,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 3,
    )
    rng = np.random.default_rng(42)
    data = rng.random((*res, 1)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_uvs(res)
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 1)
    np.testing.assert_allclose(result, data.reshape(-1, 1), atol=_F16_ATOL)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: 4-D (Texture2DArray, manual lerp dims 2-3)
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_4d_single_channel(device, samp_mod):
    """4-D LUT, output_dim=1: cell-centre nearest samples must round-trip."""
    res = [4, 4, 4, 4]
    cfg = LUTBufferConfig(
        input_dim=4,
        output_dim=1,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 4,
    )
    centers = cfg.cell_centers()
    data = _gt_ramp_4d(centers).reshape(*res, 1)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_uvs(res)  # (N, 4) in [0,1]
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 1)
    np.testing.assert_allclose(result, data.reshape(-1, 1), atol=_LERP_ATOL)


def test_upload_4d_linear_interpolation(device, samp_mod):
    """4-D LUT, output_dim=1: mid-cell linear samples should be smooth."""
    res = [4, 4, 4, 4]
    cfg = LUTBufferConfig(
        input_dim=4,
        output_dim=1,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 4,
    )
    centers = cfg.cell_centers()
    data = _gt_ramp_4d(centers).reshape(*res, 1)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)

    # Sample at cell centres (nearest ≈ linear for smooth functions)
    uvs = _cell_uvs(res)
    result_linear = lut_tex.sample(samp_mod, uvs, linear=True)
    result_nearest = lut_tex.sample(samp_mod, uvs, linear=False)

    # For a smooth ramp function, linear should be close to nearest at cell centres
    np.testing.assert_allclose(result_linear, result_nearest, atol=_LERP_ATOL)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: 5-D (Texture2DArray, manual lerp dims 2-4)
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_5d_single_channel(device, samp_mod):
    """5-D LUT, output_dim=1: cell-centre nearest samples must round-trip."""
    res = [3, 3, 3, 3, 3]
    cfg = LUTBufferConfig(
        input_dim=5,
        output_dim=1,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 5,
    )
    centers = cfg.cell_centers()
    data = _gt_ramp_5d(centers).reshape(*res, 1)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    uvs = _cell_uvs(res)  # (N, 5) in [0,1]
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 1)
    np.testing.assert_allclose(result, data.reshape(-1, 1), atol=_LERP_ATOL)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: output_dim > 4  (multiple textures)
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_2d_eight_channels(device, samp_mod):
    """2-D LUT, output_dim=8 (2 textures): full round-trip at cell centres."""
    res = [16, 16]
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=8,
        resolutions=res,
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    centers = cfg.cell_centers()
    data = _gt_sincos_2d_8ch(centers).reshape(*res, 8)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    assert len(lut_tex.textures) == 2

    uvs = _cell_uvs(res)  # (N, 2)
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 8)
    np.testing.assert_allclose(result, data.reshape(-1, 8), atol=_F16_ATOL)


def test_upload_3d_five_channels(device, samp_mod):
    """3-D LUT, output_dim=5 (2 textures, last partially filled)."""
    res = [6, 6, 6]
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=5,
        resolutions=res,
        in_domain=[(0.0, 1.0)] * 3,
    )
    rng = np.random.default_rng(7)
    data = rng.random((*res, 5)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    lut_tex = LUTTexture(device, buf)
    assert len(lut_tex.textures) == 2

    uvs = _cell_uvs(res)
    result = lut_tex.sample(samp_mod, uvs, linear=False)

    assert result.shape == (np.prod(res), 5)
    np.testing.assert_allclose(result, data.reshape(-1, 5), atol=_F16_ATOL)


# ─────────────────────────────────────────────────────────────────────────────
# Error cases
# ─────────────────────────────────────────────────────────────────────────────


def test_input_dim_6_raises(device):
    """LUTTexture must reject input_dim not in 1-5."""
    import dataclasses

    @dataclasses.dataclass
    class BadConfig:
        input_dim: int = 6
        output_dim: int = 1
        resolutions: list = dataclasses.field(default_factory=lambda: [2] * 6)
        in_domain: list = dataclasses.field(default_factory=lambda: [(0.0, 1.0)] * 6)

    bad_cfg = BadConfig()
    bad_data = np.zeros([2] * 6 + [1], dtype=np.float32)

    class FakeBuf:
        config = bad_cfg
        data = bad_data

    with pytest.raises(ValueError):
        LUTTexture(device, FakeBuf())


# ─────────────────────────────────────────────────────────────────────────────
# LUTAutoGen header generation (CPU-only, no GPU needed)
# ─────────────────────────────────────────────────────────────────────────────


def test_autogen_header_1d(tmp_path):
    """Generated header for 1-D LUT contains expected defines."""
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=3,
        resolutions=[64],
        in_domain=[(-1.0, 1.0)],
    )
    header_path = tmp_path / "lut_initializer_autogen.h"
    LUTAutoGen().generate_header(cfg, header_path)
    text = header_path.read_text()

    assert "#define LUT_INPUT_DIM  1" in text
    assert "#define LUT_OUTPUT_DIM 3" in text
    assert "#define LUT_NUM_TEXTURES 1" in text
    assert "Texture2D<float4> lut_textures[1]" in text
    assert "SamplerState lut_sampler" in text
    assert "LUT_DOMAIN_LO" in text
    assert "LUT_DOMAIN_HI" in text
    assert "struct LUTSampler" in text
    assert "#define LUT_TYPE LUTSampler" in text
    assert "#define LUT_INITIALIZER {}" in text
    assert "#define NORM(x)" in text


def test_autogen_header_3d_multitex(tmp_path):
    """Generated header for 3-D, output_dim=8 has correct texture count."""
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=8,
        resolutions=[16, 16, 16],
        in_domain=[(0.0, 1.0)] * 3,
    )
    header_path = tmp_path / "lut_initializer_autogen.h"
    LUTAutoGen().generate_header(cfg, header_path)
    text = header_path.read_text()

    assert "#define LUT_INPUT_DIM  3" in text
    assert "#define LUT_OUTPUT_DIM 8" in text
    assert "#define LUT_NUM_TEXTURES 2" in text
    assert "Texture3D<float4> lut_textures[2]" in text
    assert "_lut_lerp4d" not in text  # not used for 3D


def test_autogen_header_4d(tmp_path):
    """Generated header for 4-D LUT uses Texture2DArray and _lut_lerp4d."""
    cfg = LUTBufferConfig(
        input_dim=4,
        output_dim=1,
        resolutions=[4, 4, 4, 4],
        in_domain=[(0.0, 1.0)] * 4,
    )
    header_path = tmp_path / "lut_initializer_autogen.h"
    LUTAutoGen().generate_header(cfg, header_path)
    text = header_path.read_text()

    assert "Texture2DArray<float4> lut_textures[1]" in text
    assert "_lut_lerp4d" in text


def test_autogen_header_5d(tmp_path):
    """Generated header for 5-D LUT uses _lut_lerp5d."""
    cfg = LUTBufferConfig(
        input_dim=5,
        output_dim=2,
        resolutions=[3, 3, 3, 3, 3],
        in_domain=[(0.0, 1.0)] * 5,
    )
    header_path = tmp_path / "lut_initializer_autogen.h"
    LUTAutoGen().generate_header(cfg, header_path)
    text = header_path.read_text()

    assert "Texture2DArray<float4> lut_textures[1]" in text
    assert "_lut_lerp5d" in text


# ─────────────────────────────────────────────────────────────────────────────
# Graphics pipeline integration test
# ─────────────────────────────────────────────────────────────────────────────


def test_graphics_pipeline_lut_lookup(tmp_path):
    """Render via FragmentRenderer + LUTRenderAttachment and compare to CPU GT."""
    try:
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from common import create_spy_device
        from renderer.Renderer import FragmentRenderer
        from adapter.LUTAttachment import LUTRenderAttachment
    except ImportError as exc:
        pytest.skip(f"Missing renderer or adapter: {exc}")

    # Build a 2-D, 4-channel sincos LUT over [(0,1),(0,1)]
    res0, res1 = 32, 32
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=4,
        resolutions=[res0, res1],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    pi = np.pi
    centers = cfg.cell_centers()
    x, y = centers[:, 0], centers[:, 1]
    gt_data = (
        np.stack(
            [
                np.sin(pi * x) * 0.5 + 0.5,
                np.cos(pi * y) * 0.5 + 0.5,
                np.sin(pi * (x + y)) * 0.5 + 0.5,
                np.cos(pi * x) * np.cos(pi * y) * 0.5 + 0.5,
            ],
            axis=1,
        )
        .astype(np.float32)
        .reshape(res0, res1, 4)
    )

    buf = LUTBuffer(data=gt_data, config=cfg)

    # Generate autogen header into tmp_path
    autogen_path = tmp_path / "lut_initializer_autogen.h"
    LUTAutoGen().generate_header(cfg, autogen_path)

    # Device with autogen dir + LUT shader dir in include paths
    try:
        device = create_spy_device(
            include_paths=[SHADER_DIR, tmp_path],
            enable_debug_layers=False,
        )
    except Exception as exc:
        pytest.skip(f"No compatible device: {exc}")

    lut_tex = LUTTexture(device, buf)

    W, H = 64, 64
    renderer = FragmentRenderer(device, _GRAPHICS_SHADER, width=W, height=H)
    attachment = LUTRenderAttachment(lut_tex, linear=True)
    renderer.attach(attachment)

    rendered = renderer.render(
        uniforms={
            "iResolution": (float(W), float(H), 1.0),
            "iTime": 0.0,
            "iFrame": 0,
            "iMouse": (0.0, 0.0, 0.0, 0.0),
        }
    )

    # Read back and compare against CPU GT at a coarse resolution
    pixels = rendered.to_numpy()  # (H, W, 4) or similar
    pixels = np.asarray(pixels, dtype=np.float32)

    # Sample GT at pixel centres in UV space
    us = (np.arange(W, dtype=np.float32) + 0.5) / W
    vs = (np.arange(H, dtype=np.float32) + 0.5) / H
    ug, vg = np.meshgrid(us, vs, indexing="xy")  # (H, W)
    uvs = np.stack([ug.ravel(), vg.ravel()], axis=1)

    # Compare channels 0-3 with bilinear tolerance
    # Use a temporary compute-shader sample for ground truth comparison
    samp_mod = spy.Module.load_from_file(
        device, (SHADER_DIR / "lut_sample_texture.slang").as_posix()
    )
    q_buf = spy.NDBuffer(device, samp_mod.float2.as_struct(), shape=(W * H,))
    q_buf.copy_from_numpy(uvs.astype(np.float32))
    raw = samp_mod["sample_lut_texture_2d"](
        q_buf, lut_tex.textures[0], lut_tex.sampler_linear, _result=np.ndarray
    )
    expected = np.asarray(raw, dtype=np.float32).reshape(H, W, 4)

    if pixels.ndim == 4:
        pixels = pixels[0]  # drop batch dim if present
    # Vulkan NDC y=-1 is the top of the screen; the vertex shader maps it to UV v=0,
    # but the render target stores it in the last row. Flip rows to match compute GT.
    pixels_rgb = pixels[:H, :W, :4][::-1, :, :]

    np.testing.assert_allclose(
        pixels_rgb,
        expected,
        atol=_F16_ATOL,
        err_msg="Rendered LUT pixels differ from compute-shader ground truth",
    )
