"""Pipeline orchestration for shader-subroutine surrogate training.

The public entry points are :func:`run_pipeline` (full CLI) and
:func:`load_config` (parse a config file). Surrogate backends register
themselves via :func:`pipeline.surrogate.register_backend`.
"""

from .config import (
    DatasetConfig,
    EvaluationConfig,
    HpoConfig,
    LoggingConfig,
    LUTDefaults,
    MLPDefaults,
    ModelConfig,
    ObjectiveSpec,
    PipelineConfig,
    RenderConfig,
    WandBConfig,
    dump_config,
    load_config,
)
from .errors import PipelineError, TrialFailure
from .hpo import ConstraintsSpec, HpoResult, ParameterSpec, TrialOutcome
from .run_pipeline import run_pipeline
from .surrogate import (
    ModelContext,
    ModelStage,
    get_backend,
    register_backend,
)

__all__ = [
    "ConstraintsSpec",
    "DatasetConfig",
    "EvaluationConfig",
    "HpoConfig",
    "HpoResult",
    "LoggingConfig",
    "LUTDefaults",
    "MLPDefaults",
    "ModelConfig",
    "ModelContext",
    "ModelStage",
    "ObjectiveSpec",
    "ParameterSpec",
    "PipelineConfig",
    "RenderConfig",
    "TrialOutcome",
    "WandBConfig",
    "dump_config",
    "load_config",
    "PipelineError",
    "TrialFailure",
    "run_pipeline",
    "get_backend",
    "register_backend",
]
