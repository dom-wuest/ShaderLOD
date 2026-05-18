from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class Mapping:
    """Per-dim affine map from world space to [0,1]^IN.

    Slang counterpart: ``Mapping<IN>`` in ``shaders/ilut.slang``.

    Stored coefficients:
        scale  = 1 / (hi - lo)
        offset = lo
    so ``map(x) = (x - offset) * scale`` (optionally clamped to [0,1]).
    """

    def __init__(
        self,
        scale: Sequence[float],
        offset: Sequence[float],
        clamp: bool = True,
    ) -> None:
        self.scale = np.asarray(scale, dtype=np.float32).tolist()
        self.offset = np.asarray(offset, dtype=np.float32).tolist()
        if len(self.scale) != len(self.offset):
            raise ValueError("scale and offset must have equal length")
        self.clamp = bool(clamp)

    @classmethod
    def from_domain(
        cls,
        in_domain: Sequence[tuple[float, float]],
        clamp: bool = True,
    ) -> "Mapping":
        scale: list[float] = []
        offset: list[float] = []
        for lo, hi in in_domain:
            if hi <= lo:
                raise ValueError(f"Invalid domain entry [{lo}, {hi}] (hi <= lo)")
            scale.append(1.0 / float(hi - lo))
            offset.append(float(lo))
        return cls(scale=scale, offset=offset, clamp=clamp)

    @classmethod
    def identity(cls, input_dim: int, clamp: bool = True) -> "Mapping":
        return cls(scale=[1.0] * input_dim, offset=[0.0] * input_dim, clamp=clamp)

    @property
    def input_dim(self) -> int:
        return len(self.scale)

    # ---------- CPU helpers (mirror Slang) ----------

    def map(self, world: np.ndarray) -> np.ndarray:
        scale = np.asarray(self.scale, dtype=np.float32)
        offset = np.asarray(self.offset, dtype=np.float32)
        out = (world.astype(np.float32) - offset) * scale
        if self.clamp:
            out = np.clip(out, 0.0, 1.0)
        return out

    def reverse(self, normalized: np.ndarray) -> np.ndarray:
        scale = np.asarray(self.scale, dtype=np.float32)
        offset = np.asarray(self.offset, dtype=np.float32)
        return normalized.astype(np.float32) / scale + offset

    # ---------- Slangpy binding ----------

    def get_this(self) -> dict[str, Any]:
        return {
            "scale": list(self.scale),
            "offset": list(self.offset),
            "clamp_enabled": 1 if self.clamp else 0,
        }

    @property
    def type_name(self) -> str:
        return f"Mapping<{self.input_dim}>"
