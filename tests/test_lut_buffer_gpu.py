"""Test 2: GPU fill from target function (fill_from_target / fill_from_target_buffered)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from common import create_spy_device
from lut import (
    LUTBufferConfig,
    SHADER_DIR,
    fill_from_target,
    fill_from_target_buffered,
)

_SHADER_FILE = SHADER_DIR / "lut_fill_target.slang"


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
def fill_mod(device: spy.Device):
    return spy.Module.load_from_file(device, _SHADER_FILE.as_posix())


# ─────────────────────────────────────────────────────────────────────────────
# CPU ground-truth functions (matching the Slang shaders exactly)
# ─────────────────────────────────────────────────────────────────────────────


def _gt_ramp_1d(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, 1)


def _gt_gaussian_1d(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return np.exp(-(x**2) / (2 * sigma**2)).reshape(-1, 1)


def _gt_sincos_2d(xy: np.ndarray) -> np.ndarray:
    pi = np.pi
    x, y = xy[:, 0], xy[:, 1]
    return np.stack(
        [
            np.sin(pi * x) * 0.5 + 0.5,
            np.cos(pi * y) * 0.5 + 0.5,
            np.sin(pi * (x + y)) * 0.5 + 0.5,
        ],
        axis=1,
    )


def _gt_gaussian_2d(xy: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return np.exp(-(xy[:, 0] ** 2 + xy[:, 1] ** 2) / (2 * sigma**2)).reshape(-1, 1)


def _gt_sincos_3d(xyz: np.ndarray) -> np.ndarray:
    pi = np.pi
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    sx, cy, sz = np.sin(pi * x), np.cos(pi * y), np.sin(pi * z)
    return np.stack(
        [
            sx * 0.5 + 0.5,
            cy * 0.5 + 0.5,
            sz * 0.5 + 0.5,
            sx * cy * sz * 0.5 + 0.5,
        ],
        axis=1,
    )


def _gt_gaussian_3d(xyz: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    s2 = 2 * sigma**2
    return np.stack(
        [
            np.exp(-(xyz[:, 0] ** 2) / s2),
            np.exp(-(xyz[:, 1] ** 2) / s2),
            np.exp(-(xyz[:, 2] ** 2) / s2),
        ],
        axis=1,
    )


def _gt_ramp_5d(xyzwv: np.ndarray) -> np.ndarray:
    return xyzwv.mean(axis=1, keepdims=True)


def _gt_multi_8ch(xy: np.ndarray) -> np.ndarray:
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
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: vectorised fill (output_dim ≤ 4)
# ─────────────────────────────────────────────────────────────────────────────


def test_fill_ramp_1d(device, fill_mod):
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=1,
        resolutions=[128],
        in_domain=[(0.0, 1.0)],
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_ramp_1d")

    assert buf.data.shape == (128, 1)
    centers = cfg.cell_centers()
    gt = _gt_ramp_1d(centers[:, 0]).reshape(128, 1)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


def test_fill_gaussian_1d(device, fill_mod):
    sigma = 0.3
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=1,
        resolutions=[64],
        in_domain=[(-1.0, 1.0)],
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_gaussian_1d", sigma=sigma)

    centers = cfg.cell_centers()
    gt = _gt_gaussian_1d(centers[:, 0], sigma=sigma).reshape(64, 1)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


def test_fill_sincos_2d(device, fill_mod):
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=3,
        resolutions=[32, 32],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_sincos_2d")

    assert buf.data.shape == (32, 32, 3)
    centers = cfg.cell_centers()
    gt = _gt_sincos_2d(centers).reshape(32, 32, 3)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


def test_fill_gaussian_2d(device, fill_mod):
    sigma = 1.0
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[32, 32],
        in_domain=[(-2.0, 2.0), (-2.0, 2.0)],
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_gaussian_2d", sigma=sigma)

    centers = cfg.cell_centers()
    gt = _gt_gaussian_2d(centers, sigma=sigma).reshape(32, 32, 1)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


def test_fill_sincos_3d(device, fill_mod):
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=4,
        resolutions=[16, 16, 16],
        in_domain=[(0.0, 1.0)] * 3,
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_sincos_3d")

    assert buf.data.shape == (16, 16, 16, 4)
    centers = cfg.cell_centers()
    gt = _gt_sincos_3d(centers).reshape(16, 16, 16, 4)
    np.testing.assert_allclose(buf.data, gt, atol=1e-4)


def test_fill_gaussian_3d(device, fill_mod):
    sigma = 0.5
    cfg = LUTBufferConfig(
        input_dim=3,
        output_dim=3,
        resolutions=[16, 16, 16],
        in_domain=[(-1.0, 1.0)] * 3,
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_gaussian_3d", sigma=sigma)

    centers = cfg.cell_centers()
    gt = _gt_gaussian_3d(centers, sigma=sigma).reshape(16, 16, 16, 3)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


def test_fill_ramp_5d(device, fill_mod):
    cfg = LUTBufferConfig(
        input_dim=5,
        output_dim=1,
        resolutions=[8, 8, 8, 8, 8],
        in_domain=[(0.0, 1.0)] * 5,
    )
    buf = fill_from_target(cfg, device, fill_mod, "fill_ramp_5d")

    assert buf.data.shape == (8, 8, 8, 8, 8, 1)
    centers = cfg.cell_centers()
    gt = _gt_ramp_5d(centers).reshape(*cfg.resolutions, 1)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: buffered fill (output_dim > 4)
# ─────────────────────────────────────────────────────────────────────────────


def test_fill_multi_8ch_buffered(device, fill_mod):
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=8,
        resolutions=[32, 32],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    buf = fill_from_target_buffered(cfg, device, fill_mod, "fill_multi_8ch")

    assert buf.data.shape == (32, 32, 8)
    centers = cfg.cell_centers()
    gt = _gt_multi_8ch(centers).reshape(32, 32, 8)
    np.testing.assert_allclose(buf.data, gt, atol=1e-5)
