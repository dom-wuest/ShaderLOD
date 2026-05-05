"""Evaluation trajectory generation.

New trajectory types can be added by implementing :class:`TrajectoryGenerator`
and registering an instance in :data:`TRAJECTORY_REGISTRY` — no changes to the
pipeline orchestrator required.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from training_loop.trajectory import EvaluationTrajectory

from .config import TrajectoryConfig
from .errors import PipelineError


class TrajectoryGenerator(Protocol):
    def generate(
        self,
        config: TrajectoryConfig,
        resolution: tuple[float, float, float],
    ) -> EvaluationTrajectory:
        """Build an ordered sequence of uniform dicts from *config*."""
        ...


class LinearTimeGenerator:
    """Evenly-spaced iTime values via ``np.linspace`` over *time_interval*."""

    def generate(
        self,
        config: TrajectoryConfig,
        resolution: tuple[float, float, float],
    ) -> EvaluationTrajectory:
        t_min, t_max = config.time_interval
        times = np.linspace(t_min, t_max, config.num_samples)
        uniforms: list[dict[str, Any]] = [
            {
                "iResolution": resolution,
                "iTime": float(t),
                "iFrame": config.iFrame,
                "iMouse": config.iMouse,
            }
            for t in times
        ]
        return EvaluationTrajectory(uniforms=uniforms)


TRAJECTORY_REGISTRY: dict[str, TrajectoryGenerator] = {
    "linear_time": LinearTimeGenerator(),
}


def build_trajectory(
    config: TrajectoryConfig,
    resolution: tuple[float, float, float],
) -> EvaluationTrajectory:
    generator = TRAJECTORY_REGISTRY.get(config.type)
    if generator is None:
        available = ", ".join(sorted(TRAJECTORY_REGISTRY)) or "<none>"
        raise PipelineError(
            f"Unknown trajectory type '{config.type}'. Available: {available}."
        )
    return generator.generate(config, resolution)
