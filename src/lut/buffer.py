from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LUTBufferConfig:
    """Geometry specification for a multi-dimensional LUT."""

    input_dim: int
    output_dim: int
    resolutions: list[int]
    in_domain: list[tuple[float, float]]

    def __post_init__(self) -> None:
        assert 1 <= self.input_dim <= 6, f"input_dim must be 1-6, got {self.input_dim}"
        assert self.output_dim >= 1
        assert len(self.resolutions) == self.input_dim
        assert len(self.in_domain) == self.input_dim
        for lo, hi in self.in_domain:
            assert hi > lo, f"Domain must have hi > lo, got [{lo}, {hi}]"

    @property
    def n_cells(self) -> int:
        n = 1
        for r in self.resolutions:
            n *= r
        return n

    def cell_centers(self) -> np.ndarray:
        """Return cell-center coordinates, shape (n_cells, input_dim), float32.

        Uses C-order (last dimension varies fastest), matching numpy reshape default.
        """
        ranges = []
        for (lo, hi), r in zip(self.in_domain, self.resolutions):
            step = (hi - lo) / r
            centers = lo + step * 0.5 + np.arange(r, dtype=np.float32) * step
            ranges.append(centers)
        grids = np.meshgrid(*ranges, indexing="ij")
        coords = np.stack([g.flatten(order="C") for g in grids], axis=1)
        return coords.astype(np.float32)


@dataclass
class LUTBuffer:
    """CPU-side LUT data as a numpy array plus geometry metadata.

    ``data`` has shape ``(*resolutions, output_dim)`` and dtype float32.
    Values are raw (unnormalised); callers decide their meaning.
    """

    data: np.ndarray
    config: LUTBufferConfig

    def __post_init__(self) -> None:
        expected = tuple(self.config.resolutions) + (self.config.output_dim,)
        if self.data.shape != expected:
            raise ValueError(f"Expected data shape {expected}, got {self.data.shape}")
        if self.data.dtype != np.float32:
            self.data = self.data.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: Path | str) -> None:
        """Save to a .npz file (data + config scalars as separate arrays)."""
        path = Path(path)
        np.savez_compressed(
            path,
            data=self.data,
            input_dim=np.array(self.config.input_dim),
            output_dim=np.array(self.config.output_dim),
            resolutions=np.array(self.config.resolutions),
            in_domain=np.array(self.config.in_domain),
        )

    @classmethod
    def load(cls, path: Path | str) -> LUTBuffer:
        """Load from a .npz file written by :meth:`save`."""
        npz = np.load(path)
        cfg = LUTBufferConfig(
            input_dim=int(npz["input_dim"]),
            output_dim=int(npz["output_dim"]),
            resolutions=list(npz["resolutions"].tolist()),
            in_domain=[tuple(row) for row in npz["in_domain"].tolist()],
        )
        return cls(data=npz["data"].astype(np.float32), config=cfg)
