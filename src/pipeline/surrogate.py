"""Surrogate-backend abstraction.

Each backend (MLP, PySR, LUT, ...) implements :class:`SurrogateStage`
and is registered in :data:`SURROGATE_REGISTRY`. The orchestrator looks
up the configured backend by name and calls :meth:`SurrogateStage.optimize`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import slangpy as spy

from shader_cfg.ShaderConfig import ShaderConfig
from shader_parsing.types import FunctionInfo
from training_loop.trajectory import EvaluationTrajectory

from .config import PipelineConfig
from .errors import PipelineError
from .paths import RunPaths


@dataclass
class SurrogateContext:
    """Everything a surrogate stage needs to run.

    Bundled into a single argument so registering new backends does not
    require expanding every call signature.
    """

    config: PipelineConfig
    paths: RunPaths
    device: spy.Device
    shader_config: ShaderConfig
    shader_dir: Path
    canonical_shader_path: Path
    inference_shader_path: Path
    target_info: FunctionInfo
    dataset_payload: "DatasetPayload"
    evaluation_trajectory: EvaluationTrajectory


@dataclass
class TrialOutcome:
    """Summary of one trial within a backend run."""

    trial_id: str
    status: str  # "succeeded" | "failed"
    # Trajectory-mean of the configured texture metric (MSE or FLIP).
    # See `EvaluationConfig.metric` to know which.
    error_mean: float | None = None
    speedup_ratio_mean: float | None = None
    objective_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SurrogateResult:
    backend: str
    trials: list[TrialOutcome]
    best_trial_id: str | None
    total_duration_s: float


class SurrogateStage(Protocol):
    """Backend interface — pluggable per surrogate type."""

    name: str

    def optimize(self, ctx: SurrogateContext) -> SurrogateResult:
        """Run all trials/optimization for this backend.

        Implementations must catch per-trial errors and return a
        :class:`SurrogateResult` summarising every attempted trial.
        """
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


# Forward reference — populated by individual backend modules at import time.
SurrogateFactory = Callable[[], SurrogateStage]
SURROGATE_REGISTRY: dict[str, SurrogateFactory] = {}


def register_backend(name: str, factory: SurrogateFactory) -> None:
    SURROGATE_REGISTRY[name] = factory


def get_backend(name: str) -> SurrogateStage:
    factory = SURROGATE_REGISTRY.get(name)
    if factory is None:
        available = ", ".join(sorted(SURROGATE_REGISTRY)) or "<none>"
        raise PipelineError(
            f"Unknown surrogate backend '{name}'. Registered: {available}."
        )
    return factory()


# Late import so the registry can be populated without circular imports.
def _bootstrap() -> None:
    from .mlp_stage import MLPStage  # noqa: WPS433 (deliberate late import)

    register_backend("mlp", MLPStage)

    def _not_implemented(name: str) -> SurrogateFactory:
        def _factory() -> SurrogateStage:
            raise PipelineError(
                f"Surrogate backend '{name}' is registered but not yet implemented."
            )

        return _factory

    from .lut_stage import LUTStage  # noqa: WPS433

    register_backend("pysr", _not_implemented("pysr"))
    register_backend("lut", LUTStage)


# Forward declaration so SurrogateContext.dataset_payload type-checks.
# Populated in dataset_stage.py via runtime import.
class DatasetPayload(Protocol):
    """Marker protocol; concrete type is in :mod:`pipeline.dataset_stage`."""
