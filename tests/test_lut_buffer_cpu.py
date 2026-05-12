"""Test 1: CPU fill from dataset (fill_from_dataset) and save/load."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lut import LUTBuffer, LUTBufferConfig, fill_from_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_grid_dataset(cfg: LUTBufferConfig, noise: float = 0.0, rng_seed: int = 0):
    """Dense uniform dataset on a fine sub-grid; easy nearest-neighbour check."""
    rng = np.random.default_rng(rng_seed)
    N = cfg.n_cells * 4  # 4 points per cell
    pts = []
    for lo, hi in cfg.in_domain:
        pts.append(rng.uniform(lo, hi, N).astype(np.float32))
    X = np.stack(pts, axis=1)  # (N, input_dim)

    # Target: f(x) = mean(x) for each sample
    Y_raw = X.mean(axis=1, keepdims=True)  # (N, 1)
    if cfg.output_dim > 1:
        extra = np.tile(Y_raw, (1, cfg.output_dim - 1)) * np.arange(
            1, cfg.output_dim, dtype=np.float32
        )
        Y = np.concatenate([Y_raw, extra], axis=1)
    else:
        Y = Y_raw
    if noise:
        Y = Y + rng.normal(0, noise, Y.shape).astype(np.float32)
    return X, Y.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────


def test_fill_from_dataset_1d_shape():
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=1,
        resolutions=[32],
        in_domain=[(0.0, 1.0)],
    )
    X, Y = _make_grid_dataset(cfg)
    buf = fill_from_dataset(cfg, X, Y)
    assert buf.data.shape == (32, 1)
    assert buf.data.dtype == np.float32


def test_fill_from_dataset_2d_shape():
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=3,
        resolutions=[16, 24],
        in_domain=[(0.0, 1.0), (-1.0, 1.0)],
    )
    X, Y = _make_grid_dataset(cfg)
    buf = fill_from_dataset(cfg, X, Y)
    assert buf.data.shape == (16, 24, 3)
    assert buf.data.dtype == np.float32


def test_fill_from_dataset_values_plausible():
    """Each cell value must be close to the GT evaluated at its centre."""
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[20, 20],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    # Dataset: f(x, y) = 0.5*x + 0.5*y  at very dense grid
    N = 2000
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, (N, 2)).astype(np.float32)
    Y = (0.5 * X[:, 0:1] + 0.5 * X[:, 1:2]).astype(np.float32)

    buf = fill_from_dataset(cfg, X, Y)

    centers = cfg.cell_centers()  # (400, 2)
    gt = (0.5 * centers[:, 0] + 0.5 * centers[:, 1]).reshape(20, 20, 1)

    # With nearest-neighbour and a dense dataset the error should be < cell_size/2
    np.testing.assert_allclose(buf.data, gt, atol=0.05)


def test_fill_from_dataset_wrong_X_shape():
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[4, 4],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    X = np.zeros((10, 3), dtype=np.float32)  # wrong input_dim
    Y = np.zeros((10, 1), dtype=np.float32)
    with pytest.raises((AssertionError, ValueError)):
        fill_from_dataset(cfg, X, Y)


def test_save_load_roundtrip(tmp_path: Path):
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=3,
        resolutions=[8, 12],
        in_domain=[(-1.0, 1.0), (0.0, 2.0)],
    )
    rng = np.random.default_rng(7)
    data = rng.random((8, 12, 3)).astype(np.float32)
    buf = LUTBuffer(data=data, config=cfg)

    path = tmp_path / "test_lut.npz"
    buf.save(path)
    buf2 = LUTBuffer.load(path)

    np.testing.assert_array_equal(buf.data, buf2.data)
    assert buf2.config.input_dim == cfg.input_dim
    assert buf2.config.output_dim == cfg.output_dim
    assert buf2.config.resolutions == cfg.resolutions
    assert buf2.config.in_domain == cfg.in_domain


def test_cell_centers_1d():
    cfg = LUTBufferConfig(
        input_dim=1,
        output_dim=1,
        resolutions=[4],
        in_domain=[(0.0, 1.0)],
    )
    centers = cfg.cell_centers()
    expected = np.array([[0.125], [0.375], [0.625], [0.875]], dtype=np.float32)
    np.testing.assert_allclose(centers, expected, atol=1e-6)


def test_cell_centers_2d():
    cfg = LUTBufferConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[2, 3],
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
    )
    centers = cfg.cell_centers()  # (6, 2)
    assert centers.shape == (6, 2)
    # Dim-0 centers at 0.25, 0.75; dim-1 centers at 1/6, 3/6, 5/6
    np.testing.assert_allclose(centers[0], [0.25, 1 / 6], atol=1e-5)
    np.testing.assert_allclose(centers[1], [0.25, 3 / 6], atol=1e-5)
    np.testing.assert_allclose(centers[3], [0.75, 1 / 6], atol=1e-5)
