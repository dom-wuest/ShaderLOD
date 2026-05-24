"""Pipeline configuration dataclasses.

The pipeline is driven by a single JSON file deserialised into
:class:`PipelineConfig`. All sections except ``shader_id``,
``target_function`` and ``optimization`` are optional.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .errors import PipelineError
from .objectives import VALID_OBJECTIVE_NAMES, build_objective


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_LOSS_NAMES: frozenset[str] = frozenset(
    ["L1", "L1Relative", "MAPE", "SMAPE", "L2", "L2Relative"]
)

VALID_METRIC_NAMES: frozenset[str] = frozenset(
    ["mse_gpu", "mse_cpu", "flip_gpu", "flip_cpu"]
)


# ---------------------------------------------------------------------------
# Section dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RenderConfig:
    width: int = 256
    height: int = 256


@dataclass
class DatasetConfig:
    train_samples: int
    validation_samples: int
    max_collection_renders: int = 10_000
    buffer_dtype: str = "float32"  # "float32" | "float16"
    random_seed: int = 12345
    time_interval: tuple[float, float] = (0.0, 0.0)


@dataclass
class WandBConfig:
    project: str = "ma-lsfss"
    entity: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    mode: str = "online"  # "online" | "offline" | "disabled"


@dataclass
class EarlyStoppingConfig:
    patience: int = 18
    min_delta: float = 1e-7


@dataclass
class ModelDefaults:
    """Defaults for fields that may also be sampled by the sweep."""

    dtype: str = "float16"
    hidden_layers: int = 1
    hidden_width: int = 32
    hidden_act: str = "leaky_relu"
    output_act: str = "none"
    frequency_encoding_freqs: int = 0
    learning_rate: float = 5e-4
    grad_scale: float = 128.0
    batch_size: int = 4096
    max_iterations: int = 3_000_000
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    loss: str = "L2Relative"  # mapped to rtxns::mlp::<loss><float, fan_out>
    shuffle_training_samples: bool = True


@dataclass
class SweepConfig:
    """W&B sweep configuration (forwarded to ``wandb.sweep``).

    ``parameters`` follows the W&B sweep schema verbatim, e.g.
    ``{"hidden_width": {"values": [16, 32, 64]}}``.

    Note: ``metric`` is ignored at runtime — the pipeline always derives the
    W&B sweep metric from ``OptimizationConfig.objective``.
    """

    method: str = "bayes"
    metric: dict[str, Any] = field(
        default_factory=lambda: {"goal": "minimize", "name": "eval/error_mean"}
    )
    parameters: dict[str, Any] = field(default_factory=dict)
    count: int = 1
    sweep_id: Optional[str] = None  # attach to existing sweep when set
    early_terminate: Optional[dict[str, Any]] = None


@dataclass
class ObjectiveConfig:
    """Sweep optimisation objective combining quality (error) and speed (speedup).

    ``name`` selects the formula (see :mod:`pipeline.objectives`); ``k`` is the
    scale factor used only by ``log_speedup_scaled``. All objectives are
    maximised — ``neg_error`` returns ``-error``, effectively minimising the
    configured error metric (MSE or FLIP).

    Valid names: see ``pipeline.objectives.VALID_OBJECTIVE_NAMES``.
    """

    name: str = "neg_error"
    k: float = 50.0


@dataclass
class LUTDefaults:
    """Defaults for the LUT surrogate backend.

    ``resolution`` can be a single integer (same for every input dimension)
    or a list of per-dimension values.  ``domain`` is optional: when set it
    overrides the per-dimension min/max derived from the training dataset.
    """

    resolution: list[int] | int = 16
    sampling: str = "linear"  # "nn" | "linear"
    filling_strategy: str = "grid"  # currently only "grid"
    domain: list[tuple[float, float]] | None = None  # override dataset domain
    max_size_bytes: int = 2 * 1024**3  # safety guard against giant LUT allocations
    fill_batch_size: int = 1 << 20  # cells dispatched per fill command


@dataclass
class OptimizationConfig:
    backend: str = "mlp"  # "mlp" | "pysr" | "lut"
    wandb: WandBConfig = field(default_factory=WandBConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    model_defaults: ModelDefaults = field(default_factory=ModelDefaults)
    lut_defaults: LUTDefaults = field(default_factory=LUTDefaults)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)


@dataclass
class TrajectoryConfig:
    type: str = "linear_time"
    num_samples: int = 100
    time_interval: tuple[float, float] = (0.0, 10.0)
    iFrame: int = 32
    iMouse: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class EvaluationConfig:
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    metric: str = "mse_gpu"  # "mse_gpu" | "mse_cpu"
    correctness_resolution: tuple[int, int] | None = (
        None  # defaults to render resolution
    )
    image_trajectory_point: float = 0.0  # [0, 1] → selects still-image frame
    save_reference_image: bool = True
    save_inference_image: bool = True
    warmup_per_step: int = 10  # discarded renders before measuring each step
    measurement_frames: int = 50  # timed renders per step (performance phase)


@dataclass
class SyncConfig:
    """Optional B2 cloud sync settings.  Run upload is enabled by default; dataset upload is not."""

    enabled: bool = True
    upload_dataset: bool = False


@dataclass
class PipelineConfig:
    shader_id: str
    # str → single target; list[str] → run each; None → auto-discover all suitable functions
    target_function: str | list[str] | None = None
    transitive_globals: bool = False
    # Human-readable display name (plots, W&B). Falls back to run_id if None.
    name: Optional[str] = None
    # Name of the experiment this run belongs to (parent .experiment.json stem).
    # Populated by the suite resolver; ignored when running a single config directly.
    experiment: Optional[str] = None
    render: RenderConfig = field(default_factory=RenderConfig)
    dataset: Optional[DatasetConfig] = None
    dataset_path: Optional[str] = None  # absolute or relative .npz to reuse
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)


# ---------------------------------------------------------------------------
# (de)serialisation
# ---------------------------------------------------------------------------


def _coerce_interval(value: Any, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PipelineError(f"{field_name} must be a 2-element list [min, max]")
    return (float(value[0]), float(value[1]))


def _build_render(d: dict[str, Any]) -> RenderConfig:
    return RenderConfig(
        width=int(d.get("width", 256)),
        height=int(d.get("height", 256)),
    )


def _build_dataset(d: dict[str, Any]) -> DatasetConfig:
    if "train_samples" not in d or "validation_samples" not in d:
        raise PipelineError(
            "dataset section must include 'train_samples' and 'validation_samples'"
        )
    return DatasetConfig(
        train_samples=int(d["train_samples"]),
        validation_samples=int(d["validation_samples"]),
        max_collection_renders=int(d.get("max_collection_renders", 10_000)),
        buffer_dtype=str(d.get("buffer_dtype", "float32")),
        random_seed=int(d.get("random_seed", 12345)),
        time_interval=_coerce_interval(
            d.get("time_interval", [0.0, 0.0]), "dataset.time_interval"
        ),
    )


def _build_wandb(d: dict[str, Any]) -> WandBConfig:
    return WandBConfig(
        project=str(d.get("project", "ma-lsfss")),
        entity=d.get("entity"),
        tags=list(d.get("tags", [])),
        mode=str(d.get("mode", "online")),
    )


def _build_early_stop(d: dict[str, Any]) -> EarlyStoppingConfig:
    return EarlyStoppingConfig(
        patience=int(d.get("patience", 18)),
        min_delta=float(d.get("min_delta", 1e-7)),
    )


def _validate_loss(name: str) -> str:
    if name not in VALID_LOSS_NAMES:
        raise PipelineError(
            f"Unknown loss '{name}'. Valid values: {sorted(VALID_LOSS_NAMES)}"
        )
    return name


def _build_objective(d: dict[str, Any]) -> ObjectiveConfig:
    name = str(d.get("name", "neg_error"))
    if name not in VALID_OBJECTIVE_NAMES:
        raise PipelineError(
            f"Unknown objective '{name}'. Valid values: {sorted(VALID_OBJECTIVE_NAMES)}"
        )
    return ObjectiveConfig(name=name, k=float(d.get("k", 50.0)))


def _validate_objective_for_metric(objective_name: str, metric_name: str) -> None:
    """Reject objective/metric pairs whose math is incompatible (e.g. PSNR+FLIP)."""
    obj = build_objective(objective_name, {"k": 50.0})
    required = obj.requires_metric
    if required is None:
        return
    if not any(metric_name.startswith(prefix) for prefix in required):
        raise PipelineError(
            f"Objective '{objective_name}' requires evaluation.metric to start "
            f"with one of {list(required)}, got '{metric_name}'. PSNR-based "
            f"objectives are only meaningful for MSE-family metrics."
        )


def _build_defaults(d: dict[str, Any]) -> ModelDefaults:
    return ModelDefaults(
        dtype=str(d.get("dtype", "float16")),
        hidden_layers=int(d.get("hidden_layers", 1)),
        hidden_width=int(d.get("hidden_width", 32)),
        hidden_act=str(d.get("hidden_act", "leaky_relu")),
        output_act=str(d.get("output_act", "none")),
        frequency_encoding_freqs=int(d.get("frequency_encoding_freqs", 0)),
        learning_rate=float(d.get("learning_rate", 5e-4)),
        grad_scale=float(d.get("grad_scale", 128.0)),
        batch_size=int(d.get("batch_size", 4096)),
        max_iterations=int(d.get("max_iterations", 3_000_000)),
        early_stopping=_build_early_stop(d.get("early_stopping", {})),
        loss=_validate_loss(str(d.get("loss", "L2Relative"))),
        shuffle_training_samples=bool(d.get("shuffle_training_samples", True)),
    )


def _build_sweep(d: dict[str, Any]) -> SweepConfig:
    return SweepConfig(
        method=str(d.get("method", "bayes")),
        metric=dict(d.get("metric", {"goal": "minimize", "name": "eval/error_mean"})),
        parameters=dict(d.get("parameters", {})),
        count=int(d.get("count", 1)),
        sweep_id=d.get("sweep_id"),
        early_terminate=d.get("early_terminate"),
    )


def _build_lut_defaults(d: dict[str, Any]) -> LUTDefaults:
    raw_res = d.get("resolution", 16)
    if isinstance(raw_res, int):
        resolution: list[int] | int = raw_res
    elif isinstance(raw_res, list):
        if not raw_res or not all(isinstance(r, int) for r in raw_res):
            raise PipelineError(
                "lut_defaults.resolution must be an int or a list of ints"
            )
        resolution = [int(r) for r in raw_res]
    else:
        raise PipelineError("lut_defaults.resolution must be an int or a list of ints")

    raw_domain = d.get("domain")
    domain: list[tuple[float, float]] | None = None
    if raw_domain is not None:
        if not isinstance(raw_domain, list) or not all(
            isinstance(e, (list, tuple)) and len(e) == 2 for e in raw_domain
        ):
            raise PipelineError("lut_defaults.domain must be a list of [lo, hi] pairs")
        domain = [(float(e[0]), float(e[1])) for e in raw_domain]

    return LUTDefaults(
        resolution=resolution,
        sampling=str(d.get("sampling", "linear")),
        filling_strategy=str(d.get("filling_strategy", "grid")),
        domain=domain,
        max_size_bytes=int(d.get("max_size_bytes", 2 * 1024**3)),
        fill_batch_size=int(d.get("fill_batch_size", 1 << 20)),
    )


def _build_optimization(d: dict[str, Any]) -> OptimizationConfig:
    return OptimizationConfig(
        backend=str(d.get("backend", "mlp")),
        wandb=_build_wandb(d.get("wandb", {})),
        sweep=_build_sweep(d.get("sweep", {})),
        model_defaults=_build_defaults(d.get("model_defaults", {})),
        lut_defaults=_build_lut_defaults(d.get("lut_defaults", {})),
        objective=_build_objective(d.get("objective", {})),
    )


def _build_trajectory(d: dict[str, Any]) -> TrajectoryConfig:
    raw_mouse = d.get("iMouse", [0.0, 0.0, 0.0, 0.0])
    if not isinstance(raw_mouse, (list, tuple)) or len(raw_mouse) != 4:
        raise PipelineError("evaluation.trajectory.iMouse must be a 4-element list")
    return TrajectoryConfig(
        type=str(d.get("type", "linear_time")),
        num_samples=int(d.get("num_samples", 100)),
        time_interval=_coerce_interval(
            d.get("time_interval", [0.0, 10.0]), "evaluation.trajectory.time_interval"
        ),
        iFrame=int(d.get("iFrame", 32)),
        iMouse=(
            float(raw_mouse[0]),
            float(raw_mouse[1]),
            float(raw_mouse[2]),
            float(raw_mouse[3]),
        ),
    )


def _build_evaluation(d: dict[str, Any]) -> EvaluationConfig:
    cr = d.get("correctness_resolution")
    if cr is not None:
        if not isinstance(cr, (list, tuple)) or len(cr) != 2:
            raise PipelineError(
                "evaluation.correctness_resolution must be a 2-element list [width, height]"
            )
        correctness_resolution: tuple[int, int] | None = (int(cr[0]), int(cr[1]))
    else:
        correctness_resolution = None

    image_trajectory_point = float(d.get("image_trajectory_point", 0.0))
    if not 0.0 <= image_trajectory_point <= 1.0:
        raise PipelineError("evaluation.image_trajectory_point must be in [0, 1]")

    metric_name = str(d.get("metric", "mse_gpu"))
    if metric_name not in VALID_METRIC_NAMES:
        raise PipelineError(
            f"Unknown evaluation.metric '{metric_name}'. "
            f"Valid values: {sorted(VALID_METRIC_NAMES)}"
        )

    return EvaluationConfig(
        trajectory=_build_trajectory(d.get("trajectory", {})),
        metric=metric_name,
        correctness_resolution=correctness_resolution,
        image_trajectory_point=image_trajectory_point,
        save_reference_image=bool(d.get("save_reference_image", True)),
        save_inference_image=bool(d.get("save_inference_image", True)),
        warmup_per_step=int(d.get("warmup_per_step", 10)),
        measurement_frames=int(d.get("measurement_frames", 50)),
    )


def parse_config(raw: dict[str, Any], *, source: str = "<dict>") -> PipelineConfig:
    """Validate a pre-loaded config dict and build a :class:`PipelineConfig`.

    ``source`` is used in error messages only (e.g. the originating file path).
    """
    if not isinstance(raw, dict):
        raise PipelineError(f"Config root must be an object, got {type(raw).__name__}")

    if "shader_id" not in raw:
        raise PipelineError(
            f"Config must include 'shader_id' at the root (in {source})."
        )

    # target_function: string | list[str] | absent (None → auto-discover)
    raw_tf = raw.get("target_function")
    if raw_tf is None:
        target_function: str | list[str] | None = None
    elif isinstance(raw_tf, str):
        if not raw_tf.strip():
            raise PipelineError("'target_function' must not be an empty string")
        target_function = raw_tf
    elif isinstance(raw_tf, list):
        if not raw_tf:
            raise PipelineError("'target_function' list must not be empty")
        if not all(isinstance(x, str) for x in raw_tf):
            raise PipelineError("'target_function' list entries must all be strings")
        target_function = [str(x) for x in raw_tf]
    else:
        raise PipelineError(
            f"'target_function' must be a string, a list of strings, or absent "
            f"(for auto-discovery); got {type(raw_tf).__name__}"
        )

    optimization_raw = raw.get("optimization")
    if not isinstance(optimization_raw, dict):
        raise PipelineError("Config must include an 'optimization' section.")

    sync_raw = raw.get("sync")
    if isinstance(sync_raw, dict):
        sync = SyncConfig(
            enabled=bool(sync_raw.get("enabled", True)),
            upload_dataset=bool(sync_raw.get("upload_dataset", False)),
        )
    else:
        sync = SyncConfig()

    raw_name = raw.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        raise PipelineError("'name' must be a string when present")

    raw_experiment = raw.get("experiment")
    if raw_experiment is not None and not isinstance(raw_experiment, str):
        raise PipelineError("'experiment' must be a string when present")

    cfg = PipelineConfig(
        shader_id=str(raw["shader_id"]),
        target_function=target_function,
        transitive_globals=bool(raw.get("transitive_globals", False)),
        name=raw_name,
        experiment=raw_experiment,
        render=_build_render(raw.get("render", {})),
        dataset=_build_dataset(raw["dataset"]) if raw.get("dataset") else None,
        dataset_path=raw.get("dataset_path"),
        optimization=_build_optimization(optimization_raw),
        evaluation=_build_evaluation(raw.get("evaluation", {})),
        sync=sync,
    )

    # Cross-section validation: some objectives bake in metric-specific math.
    _validate_objective_for_metric(
        cfg.optimization.objective.name, cfg.evaluation.metric
    )

    return cfg


def load_config(path: Path | str) -> PipelineConfig:
    """Load and validate the top-level pipeline JSON config."""
    config_path = Path(path)
    if not config_path.is_file():
        raise PipelineError(f"Config file not found: {config_path}")

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Invalid JSON in {config_path}: {exc}") from exc

    return parse_config(raw, source=str(config_path))


def dump_config(config: PipelineConfig, path: Path | str) -> None:
    """Write the resolved (defaults-filled) config to disk for reproducibility."""
    Path(path).write_text(
        json.dumps(asdict(config), indent=2, default=str), encoding="utf-8"
    )
