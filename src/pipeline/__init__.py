"""Pipeline orchestration for shader-subroutine surrogate training.

The public entry points are :func:`run_pipeline` (full CLI) and
:func:`load_config` (parse a config file). Surrogate backends register
themselves via :func:`pipeline.surrogate.register_backend`.
"""

from .config import (
    DatasetConfig,
    EvaluationConfig,
    ModelDefaults,
    ObjectiveConfig,
    OptimizationConfig,
    PipelineConfig,
    RenderConfig,
    SweepConfig,
    WandBConfig,
    dump_config,
    load_config,
)
from .errors import PipelineError, TrialFailure
from .run_pipeline import run_pipeline
from .surrogate import (
    SurrogateContext,
    SurrogateResult,
    SurrogateStage,
    TrialOutcome,
    get_backend,
    register_backend,
)

__all__ = [
    "DatasetConfig",
    "EvaluationConfig",
    "ModelDefaults",
    "ObjectiveConfig",
    "OptimizationConfig",
    "PipelineConfig",
    "RenderConfig",
    "SweepConfig",
    "WandBConfig",
    "dump_config",
    "load_config",
    "PipelineError",
    "TrialFailure",
    "run_pipeline",
    "SurrogateContext",
    "SurrogateResult",
    "SurrogateStage",
    "TrialOutcome",
    "get_backend",
    "register_backend",
]
