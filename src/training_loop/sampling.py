from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypeAlias, cast

import numpy as np


class UniformSamplingStrategy(Protocol):
    def sample_uniforms(
        self, *, phase: str, epoch: int, render_index: int
    ) -> dict[str, Any]:
        """Return renderer uniforms for collecting one render pass of samples."""
        raise NotImplementedError(
            "UniformSamplingStrategy must implement sample_uniforms(...)"
        )


UniformSamplingCallable: TypeAlias = (
    Callable[..., dict[str, Any]] | Callable[[str, int, int], dict[str, Any]]
)


@dataclass
class TimeUniformSampler:
    """Uniformly sample iTime and return Shadertoy-style uniforms."""

    resolution: tuple[float, float, float]
    time_interval: tuple[float, float] = (0.0, 1.0)
    start_frame: int = 0
    mouse: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    random_seed: int | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        min_time, max_time = self.time_interval
        if max_time < min_time:
            raise ValueError("time_interval must satisfy min_time <= max_time")
        if len(self.resolution) != 3:
            raise ValueError(
                "resolution must be 3D: (width, height, depth_or_pixel_aspect)"
            )
        if len(self.mouse) != 4:
            raise ValueError("mouse must be 4D: (x, y, click_x, click_y)")
        self._rng = np.random.default_rng(self.random_seed)

    def sample_uniforms(
        self, *, phase: str, epoch: int, render_index: int
    ) -> dict[str, Any]:
        frame = self.start_frame + render_index
        min_time, max_time = self.time_interval
        sampled_time = float(self._rng.uniform(min_time, max_time))
        return {
            "iResolution": self.resolution,
            "iMouse": self.mouse,
            "iFrame": frame,
            "iTime": sampled_time,
        }


def sample_uniforms(
    strategy: UniformSamplingStrategy | UniformSamplingCallable,
    *,
    phase: str,
    epoch: int,
    render_index: int,
) -> dict[str, Any]:
    """Resolve uniforms from a strategy object or callable."""
    if hasattr(strategy, "sample_uniforms"):
        uniforms = strategy.sample_uniforms(
            phase=phase,
            epoch=epoch,
            render_index=render_index,
        )
    else:
        if not callable(strategy):
            raise TypeError(
                "Uniform sampling strategy must define sample_uniforms(...) or be callable."
            )
        strategy_fn = cast(Callable[..., dict[str, Any]], strategy)
        uniforms = strategy_fn(phase=phase, epoch=epoch, render_index=render_index)

    if uniforms is None:
        return {}
    if not isinstance(uniforms, dict):
        raise TypeError(
            "Uniform sampling strategy must return a dict[str, Any] of renderer uniforms."
        )
    return uniforms
