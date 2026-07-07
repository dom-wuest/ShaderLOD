"""Surrogate-model-backend abstraction.

Each backend (MLP, LUT, PySR, ...) implements :class:`ModelStage` and
is registered in :data:`MODEL_REGISTRY`. The orchestrator looks up the
configured backend by :attr:`ModelConfig.type` and calls
:meth:`ModelStage.optimize`. Backends use :func:`pipeline.hpo.run_hpo`
to drive trials, so they never touch W&B or Ax directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import slangpy as spy

from shader_cfg.ShaderConfig import ShaderConfig
from shader_parsing.types import FunctionInfo
from training_loop.evaluation import ReferencePerformance
from training_loop.trajectory import EvaluationTrajectory

from .config import PipelineConfig
from .errors import PipelineError
from .hpo import HpoResult
from .paths import RunPaths


@dataclass
class ModelContext:
    """Everything a model backend needs to run.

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
    # Shared once-per-run reference timing; every trial reuses it as its
    # speedup denominator instead of re-measuring the reference shader.
    reference_performance: ReferencePerformance


class ModelStage(Protocol):
    """Backend interface — pluggable per model type."""

    name: str

    def optimize(self, ctx: ModelContext) -> HpoResult:
        """Run all trials for this backend.

        Implementations must catch per-trial errors and return a fully
        populated :class:`HpoResult`.
        """
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


ModelFactory = Callable[[], ModelStage]
MODEL_REGISTRY: dict[str, ModelFactory] = {}


def register_backend(name: str, factory: ModelFactory) -> None:
    MODEL_REGISTRY[name] = factory


def get_backend(name: str) -> ModelStage:
    factory = MODEL_REGISTRY.get(name)
    if factory is None:
        available = ", ".join(sorted(MODEL_REGISTRY)) or "<none>"
        raise PipelineError(f"Unknown model backend '{name}'. Registered: {available}.")
    return factory()


# Late import so the registry can be populated without circular imports.
def _bootstrap() -> None:
    from .mlp_stage import MLPStage  # noqa: WPS433
    from .lut_stage import LUTStage  # noqa: WPS433
    from .pysr_stage import PySRStage  # noqa: WPS433

    register_backend("mlp", MLPStage)
    register_backend("lut", LUTStage)
    register_backend("pysr", PySRStage)


# Forward declaration so ModelContext.dataset_payload type-checks.
# Populated in dataset_stage.py via runtime import.
class DatasetPayload(Protocol):
    """Marker protocol; concrete type is in :mod:`pipeline.dataset_stage`."""
