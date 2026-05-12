from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree

from lut.buffer import LUTBuffer, LUTBufferConfig


def fill_from_dataset(
    cfg: LUTBufferConfig,
    X: np.ndarray,
    Y: np.ndarray,
) -> LUTBuffer:
    """Fill a LUTBuffer by nearest-neighbour lookup into a dataset.

    For each grid cell (identified by its centre coordinate), find the
    closest point in X and copy the corresponding row of Y.

    Args:
        cfg: LUT geometry.
        X:   Dataset inputs,  shape (N, input_dim),  float32.
        Y:   Dataset outputs, shape (N, output_dim), float32.

    Returns:
        LUTBuffer with data shape (*resolutions, output_dim).
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] != cfg.input_dim:
        raise ValueError(f"X must be (N, {cfg.input_dim}), got {X.shape}")
    if Y.ndim != 2 or Y.shape[1] != cfg.output_dim:
        raise ValueError(f"Y must be (N, {cfg.output_dim}), got {Y.shape}")

    cell_centers = cfg.cell_centers()  # (n_cells, input_dim)
    tree = KDTree(X)
    _, indices = tree.query(cell_centers, workers=-1)  # (n_cells,)

    data = Y[indices].reshape(*cfg.resolutions, cfg.output_dim)
    return LUTBuffer(data=data.astype(np.float32), config=cfg)
