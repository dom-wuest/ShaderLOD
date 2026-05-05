"""Evaluation trajectory — an ordered, precomputed sequence of uniform dicts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EvaluationTrajectory:
    """Immutable sequence of renderer uniform dicts shared across all evaluations."""

    uniforms: list[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.uniforms)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.uniforms[idx]
