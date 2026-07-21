"""Pipeline configuration dataclasses.

The pipeline is driven by a single JSON file deserialised into
:class:`PipelineConfig`. The schema splits the old ``optimization`` block
into three clearer sections:

- ``model``    — what surrogate to build (MLP / LUT / PySR) and its defaults.
- ``hpo``      — optimizer-agnostic hyperparameter optimisation block
                 (parameters, objective, constraints, budget).
- ``logging``  — where to send run logs (W&B project / entity / tags).

See :doc:`docs/pipeline.md` for the field-by-field reference.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .errors import PipelineError
from .hpo.constraints import ConstraintsSpec
from .hpo.parameters import ParameterSpec, parse_parameters
from .objectives import VALID_OBJECTIVE_NAMES, build_objective


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_LOSS_NAMES: frozenset[str] = frozenset(
    ["L1", "L1Relative", "MAPE", "SMAPE", "L2", "L2Relative"]
)

# Keep in sync with ``_ACTIVATIONS`` in pipeline.mlp_stage, which maps these
# names to the rtxns ``Activation`` classes in rtxns.NeuralModules.
VALID_ACTIVATION_NAMES: frozenset[str] = frozenset(
    [
        "none",
        "linear",
        "exponential",
        "shifted_exponential",
        "relu",
        "leaky_relu",
        "sigmoid",
        "swish",
        "tanh",
    ]
)

VALID_METRIC_NAMES: frozenset[str] = frozenset(
    [
        "mse_gpu",
        "mse_cpu",
        "rmse_gpu",
        "rmse_cpu",
        "mrse_gpu",
        "mrse_cpu",
        "flip_gpu",
        "flip_cpu",
    ]
)

VALID_MODEL_TYPES: frozenset[str] = frozenset(["mlp", "lut", "pysr"])
VALID_PYSR_MULTI_OUTPUT_STRATEGIES: frozenset[str] = frozenset(
    ["rank_align", "best", "exhaustive"]
)
VALID_OPTIMIZERS: frozenset[str] = frozenset(["wandb", "ax"])
VALID_STRATEGIES: frozenset[str] = frozenset(["bayes", "random", "grid"])
VALID_OBJECTIVE_MODES: frozenset[str] = frozenset(["single", "multi"])


# ---------------------------------------------------------------------------
# Top-level sections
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
    # Per-sample acceptance probability during collection. 1.0 accepts every
    # candidate sample; lower values reject samples in the collection shader so
    # more frames must render to fill a fixed-size buffer (isolates frame-count
    # from dataset-size effects). Raise max_collection_renders accordingly.
    acceptance_probability: float = 1.0


@dataclass
class WandBConfig:
    """W&B logging configuration. The pipeline always logs to W&B (online
    or offline); :class:`HpoConfig.optimizer` controls who *drives* the
    HPO loop.
    """

    project: str = "ma-lsfss"
    entity: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    mode: str = "online"  # "online" | "offline" | "disabled"


@dataclass
class LoggingConfig:
    wandb: WandBConfig = field(default_factory=WandBConfig)


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    patience: int = 18
    min_delta: float = 1e-7


@dataclass
class MLPDefaults:
    """Defaults for MLP-trial hyperparameters not sampled by the HPO."""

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
    loss: str = "L2Relative"
    shuffle_training_samples: bool = True


@dataclass
class LUTDefaults:
    """Defaults for the LUT backend.

    ``resolution`` can be a single integer (same for every input dim) or a
    list of per-dimension values. ``domain`` is optional: when set it
    overrides the per-dimension min/max derived from the dataset.
    """

    resolution: list[int] | int = 16
    sampling: str = "linear"  # "nn" | "linear"
    filling_strategy: str = "grid"
    domain: list[tuple[float, float]] | None = None
    max_size_bytes: int = 2 * 1024**3
    fill_batch_size: int = 1 << 20


@dataclass
class PySRDefaults:
    """Defaults for the PySR backend.

    A single ``pysr.fit`` yields a whole Pareto front of expressions; the stage
    evaluates each one as its own trial. Field defaults mirror PySR's own
    defaults, except for a GPU-sensible operator vocabulary. Operator strings must
    be Slang-translatable (see ``shader_parsing.pysr_transpile``); ``frac`` is
    auto-defined as ``x - floor(x)`` and wired up in ``pysr_stage.build_regressor``.

    Operator lists accept either a bare name (``"sin"``) or an annotated entry
    (``{"op": "sin", "cost": 3}``). ``binary_operators`` / ``unary_operators``
    always hold the bare names; the explicitly given costs are collected into
    :attr:`operator_costs`, which ``pysr_stage.build_regressor`` passes to
    ``PySRRegressor`` as ``complexity_of_operators``. Operators without an
    explicit cost are absent from the map and keep PySR's default cost of 1.

    ``multi_output_strategy`` selects how, for ``fan_out > 1``, per-output Pareto
    fronts are combined into evaluatable candidates: ``rank_align`` pairs the
    k-th member of each front (implemented); ``best`` takes each output's
    selected best (one candidate); ``exhaustive`` is reserved (cartesian product).

    ``extra_options`` is an escape hatch merged verbatim into the
    ``PySRRegressor`` constructor — for knobs not surfaced here (e.g. future
    ``warm_start`` / HPO experiments) without a schema change.
    """

    niterations: int = 100
    populations: int = 31
    population_size: int = 27
    ncycles_per_iteration: int = 380
    maxsize: int = 30
    maxdepth: int | None = None
    parsimony: float = 0.0
    model_selection: str = "best"
    binary_operators: list[str] = field(
        default_factory=lambda: ["+", "-", "*", "/", "min", "max", "pow", "mod"]
    )
    unary_operators: list[str] = field(
        default_factory=lambda: [
            "sin",
            "cos",
            "exp",
            "sqrt",
            "tanh",
            "abs",
            "log",
            "acos",
            "tan",
            "frac",
        ]
    )
    # Derived from the annotated operator entries — name -> cost, explicit only.
    operator_costs: dict[str, int] = field(default_factory=dict)
    random_state: int | None = None
    parallelism: str | None = None
    deterministic: bool = False
    multi_output_strategy: str = "rank_align"
    max_candidates: int | None = None
    # Symbolic regression evaluates every candidate on every data point, so it
    # does not need (and is impractical with) millions of rows. Randomly
    # subsample the training set to this many points before fitting; None uses
    # the full set. 10k is PySR's recommended practical ceiling.
    fit_subsample: int | None = 10_000
    extra_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Surrogate-model choice and per-backend defaults."""

    type: str = "mlp"  # "mlp" | "lut" | "pysr"
    mlp: MLPDefaults = field(default_factory=MLPDefaults)
    lut: LUTDefaults = field(default_factory=LUTDefaults)
    pysr: PySRDefaults = field(default_factory=PySRDefaults)


# ---------------------------------------------------------------------------
# HPO section
# ---------------------------------------------------------------------------


@dataclass
class ObjectiveSpec:
    """How the optimizer scalarises a trial.

    - ``mode == "single"`` — ``formula`` is one of
      :data:`pipeline.objectives.VALID_OBJECTIVE_NAMES`.
    - ``mode == "multi"`` — Ax-only; hard-wired to *minimise error* +
      *maximise speedup*; ``formula`` is None.
    """

    mode: str = "single"
    # Name from objectives._REGISTRY (with backwards-compat aliases).
    formula_name: str = "neg_error"
    # Optional hyperparameter for parameterised objectives (LogSpeedupScaled, Additive).
    formula_k: float = 50.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode}
        if self.mode == "single":
            out["formula"] = {"name": self.formula_name, "k": self.formula_k}
        return out


@dataclass
class HpoConfig:
    """Hyperparameter-optimisation configuration (optimizer-agnostic)."""

    optimizer: str = "wandb"  # "wandb" | "ax"
    strategy: str = "bayes"  # "bayes" | "random" | "grid"
    trials: int = 1
    parameters: list[ParameterSpec] = field(default_factory=list)
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    constraints: ConstraintsSpec = field(default_factory=ConstraintsSpec)
    # Backend-specific knob bags. Each backend ignores the section it doesn't own.
    ax: dict[str, Any] = field(default_factory=dict)
    wandb: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluation / sync / trajectory (unchanged from prior schema)
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryConfig:
    type: str = "linear_time"
    num_samples: int = 100
    time_interval: tuple[float, float] = (0.0, 10.0)
    iFrame: int = 32
    iMouse: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class ReferenceEvaluationConfig:
    """Settings for the once-per-run reference timing measurement.

    The reference render time is identical for every candidate, so it is
    measured once (with a larger frame budget than any candidate could afford)
    and reused as the shared speedup denominator for all trials.
    """

    startup_frames: int = 100
    warmup_per_step: int = 10
    measurement_frames: int = 200
    # Re-measure the reference with identical settings after the sweep and
    # write reference_eval_report_post.json — a diagnostic drift check only;
    # trial speedups always use the initial measurement.
    remeasure_after_sweep: bool = False


@dataclass
class EvaluationConfig:
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    # mse_gpu | mse_cpu | rmse_gpu | rmse_cpu | mrse_gpu | mrse_cpu | flip_gpu | flip_cpu
    metric: str = "mse_gpu"
    correctness_resolution: tuple[int, int] | None = None
    image_trajectory_point: float = 0.0
    save_reference_image: bool = True
    save_inference_image: bool = True
    # Frames rendered (and discarded) once before the first trajectory step so
    # GPU clocks ramp up; warmup_per_step then only handles per-step effects.
    startup_frames: int = 100
    warmup_per_step: int = 10
    measurement_frames: int = 50
    reference: ReferenceEvaluationConfig = field(
        default_factory=ReferenceEvaluationConfig
    )


@dataclass
class SyncConfig:
    enabled: bool = True
    upload_dataset: bool = False
    # Per-trial ``lut.npz`` files larger than this (in MB) are skipped during
    # B2 upload — compressed LUTs can still be huge. Set to 0 to disable the
    # cap and upload every LUT regardless of size.
    max_lut_upload_mb: float = 30.0


@dataclass
class ProfilingConfig:
    """GPU profiling controls.

    Debug-group markers for Nsight Graphics and friends are always emitted —
    they are essentially free and make traces navigable. Timestamp queries
    add a small per-region overhead plus a CPU/GPU sync at collection time
    and are gated by ``timestamps_enabled``.
    """

    timestamps_enabled: bool = False
    log_per_step_to_wandb: bool = True
    max_regions: int = 256
    # CPU-side wall-clock profiling level: "off" | "coarse" | "fine". See
    # common.CpuProfiler.ProfileLevel. "off" is zero-overhead; "fine" records
    # the per-epoch CPU breakdown inside the training loop.
    cpu_level: str = "off"


@dataclass
class CheckpointConfig:
    """Opt-in dump of intermediate MLP weights at log-spaced epochs.

    Disabled by default — when disabled the training loop performs no GPU
    readback and no disk I/O for checkpointing. When enabled, the model is
    serialized and written to the trial directory at epochs ``ceil(base**k)``
    for ``k = 0, 1, 2, …`` (deduped): ``base=2`` → 1, 2, 4, 8, 16, …
    """

    enabled: bool = False
    base: float = 2.0


# ---------------------------------------------------------------------------
# Top-level container
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    shader_id: str
    target_function: str | list[str] | None = None
    transitive_globals: bool = False
    name: Optional[str] = None
    experiment: Optional[str] = None
    render: RenderConfig = field(default_factory=RenderConfig)
    dataset: Optional[DatasetConfig] = None
    dataset_path: Optional[str] = None
    model: ModelConfig = field(default_factory=ModelConfig)
    hpo: HpoConfig = field(default_factory=HpoConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)


# ---------------------------------------------------------------------------
# Section builders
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
    acceptance_probability = float(d.get("acceptance_probability", 1.0))
    if not 0.0 < acceptance_probability <= 1.0:
        raise PipelineError(
            "dataset.acceptance_probability must be in (0, 1], got "
            f"{acceptance_probability}"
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
        acceptance_probability=acceptance_probability,
    )


def _build_wandb(d: dict[str, Any]) -> WandBConfig:
    return WandBConfig(
        project=str(d.get("project", "ma-lsfss")),
        entity=d.get("entity"),
        tags=list(d.get("tags", [])),
        mode=str(d.get("mode", "online")),
    )


def _build_logging(d: dict[str, Any]) -> LoggingConfig:
    if not isinstance(d, dict):
        raise PipelineError("'logging' must be an object")
    return LoggingConfig(wandb=_build_wandb(d.get("wandb", {})))


def _build_early_stop(d: dict[str, Any]) -> EarlyStoppingConfig:
    return EarlyStoppingConfig(
        enabled=bool(d.get("enabled", True)),
        patience=int(d.get("patience", 18)),
        min_delta=float(d.get("min_delta", 1e-7)),
    )


def _validate_loss(name: str) -> str:
    if name not in VALID_LOSS_NAMES:
        raise PipelineError(
            f"Unknown loss '{name}'. Valid values: {sorted(VALID_LOSS_NAMES)}"
        )
    return name


def _validate_activation(name: str, field_name: str) -> str:
    if name.lower() not in VALID_ACTIVATION_NAMES:
        raise PipelineError(
            f"Unknown {field_name} '{name}'. "
            f"Valid values: {sorted(VALID_ACTIVATION_NAMES)}"
        )
    return name


def _build_mlp_defaults(d: dict[str, Any]) -> MLPDefaults:
    return MLPDefaults(
        dtype=str(d.get("dtype", "float16")),
        hidden_layers=int(d.get("hidden_layers", 1)),
        hidden_width=int(d.get("hidden_width", 32)),
        hidden_act=_validate_activation(
            str(d.get("hidden_act", "leaky_relu")), "model.mlp.hidden_act"
        ),
        output_act=_validate_activation(
            str(d.get("output_act", "none")), "model.mlp.output_act"
        ),
        frequency_encoding_freqs=int(d.get("frequency_encoding_freqs", 0)),
        learning_rate=float(d.get("learning_rate", 5e-4)),
        grad_scale=float(d.get("grad_scale", 128.0)),
        batch_size=int(d.get("batch_size", 4096)),
        max_iterations=int(d.get("max_iterations", 3_000_000)),
        early_stopping=_build_early_stop(d.get("early_stopping", {})),
        loss=_validate_loss(str(d.get("loss", "L2Relative"))),
        shuffle_training_samples=bool(d.get("shuffle_training_samples", True)),
    )


def _build_lut_defaults(d: dict[str, Any]) -> LUTDefaults:
    raw_res = d.get("resolution", 16)
    if isinstance(raw_res, int):
        resolution: list[int] | int = raw_res
    elif isinstance(raw_res, list):
        if not raw_res or not all(isinstance(r, int) for r in raw_res):
            raise PipelineError("model.lut.resolution must be an int or a list of ints")
        resolution = [int(r) for r in raw_res]
    else:
        raise PipelineError("model.lut.resolution must be an int or a list of ints")

    raw_domain = d.get("domain")
    domain: list[tuple[float, float]] | None = None
    if raw_domain is not None:
        if not isinstance(raw_domain, list) or not all(
            isinstance(e, (list, tuple)) and len(e) == 2 for e in raw_domain
        ):
            raise PipelineError("model.lut.domain must be a list of [lo, hi] pairs")
        domain = [(float(e[0]), float(e[1])) for e in raw_domain]

    return LUTDefaults(
        resolution=resolution,
        sampling=str(d.get("sampling", "linear")),
        filling_strategy=str(d.get("filling_strategy", "grid")),
        domain=domain,
        max_size_bytes=int(d.get("max_size_bytes", 2 * 1024**3)),
        fill_batch_size=int(d.get("fill_batch_size", 1 << 20)),
    )


def _build_str_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise PipelineError(f"{field_name} must be a non-empty list of strings")
    if not all(isinstance(v, str) for v in value):
        raise PipelineError(f"{field_name} entries must all be strings")
    return [str(v) for v in value]


def _build_operator_list(
    value: Any, field_name: str
) -> tuple[list[str], dict[str, int]]:
    """Parse a PySR operator list into ``(names, explicit_costs)``.

    Each entry is either a bare operator name (``"sin"``) or an annotated object
    (``{"op": "sin", "cost": 3}``). Omitting ``cost`` keeps PySR's default of 1,
    in which case the operator does not appear in the returned cost map.
    """
    if not isinstance(value, list) or not value:
        raise PipelineError(f"{field_name} must be a non-empty list")

    names: list[str] = []
    costs: dict[str, int] = {}
    for i, entry in enumerate(value):
        where = f"{field_name}[{i}]"
        if isinstance(entry, str):
            name, cost = entry, None
        elif isinstance(entry, dict):
            unknown = sorted(set(entry) - {"op", "cost"})
            if unknown:
                raise PipelineError(
                    f"{where} has unknown key(s) {unknown}; valid keys are "
                    f"'op' and 'cost'"
                )
            name = entry.get("op")
            if not isinstance(name, str) or not name:
                raise PipelineError(f"{where} must set 'op' to a non-empty string")
            cost = entry.get("cost")
            if cost is not None:
                if isinstance(cost, bool) or not isinstance(cost, int):
                    raise PipelineError(
                        f"{where}.cost must be an integer, got {cost!r}"
                    )
                if cost < 1:
                    raise PipelineError(f"{where}.cost must be >= 1, got {cost}")
        else:
            raise PipelineError(
                f"{where} must be an operator name or an object "
                f'{{"op": <name>, "cost": <int>}}, got {type(entry).__name__}'
            )

        if name in names:
            raise PipelineError(f"{where} repeats operator '{name}'")
        names.append(name)
        if cost is not None:
            costs[name] = cost

    return names, costs


def _merge_operator_costs(
    binary_costs: dict[str, int], unary_costs: dict[str, int]
) -> dict[str, int]:
    """Merge the two cost maps — PySR keys complexity by operator *name* only."""
    for name, cost in unary_costs.items():
        if name in binary_costs and binary_costs[name] != cost:
            raise PipelineError(
                f"Operator '{name}' is listed in both model.pysr.binary_operators "
                f"and model.pysr.unary_operators with different costs "
                f"({binary_costs[name]} vs {cost}); PySR keys operator complexity "
                f"by name, so it must be the same in both."
            )
    return {**binary_costs, **unary_costs}


def _build_pysr_defaults(d: dict[str, Any]) -> PySRDefaults:
    if not isinstance(d, dict):
        raise PipelineError("'model.pysr' must be an object")

    defaults = PySRDefaults()

    strategy = str(d.get("multi_output_strategy", defaults.multi_output_strategy))
    if strategy not in VALID_PYSR_MULTI_OUTPUT_STRATEGIES:
        raise PipelineError(
            f"Unknown model.pysr.multi_output_strategy '{strategy}'. "
            f"Valid: {sorted(VALID_PYSR_MULTI_OUTPUT_STRATEGIES)}"
        )

    if "complexity_of_operators" in d:
        raise PipelineError(
            "model.pysr.complexity_of_operators has been removed. Specify the "
            'cost where the operator is declared instead, e.g. "unary_operators": '
            '["cos", {"op": "sin", "cost": 3}].'
        )

    binary, binary_costs = (
        _build_operator_list(d["binary_operators"], "model.pysr.binary_operators")
        if "binary_operators" in d
        else (list(defaults.binary_operators), {})
    )
    unary, unary_costs = (
        _build_operator_list(d["unary_operators"], "model.pysr.unary_operators")
        if "unary_operators" in d
        else (list(defaults.unary_operators), {})
    )
    operator_costs = _merge_operator_costs(binary_costs, unary_costs)

    raw_max = d.get("max_candidates", defaults.max_candidates)
    max_candidates = int(raw_max) if raw_max is not None else None

    raw_subsample = d.get("fit_subsample", defaults.fit_subsample)
    fit_subsample = int(raw_subsample) if raw_subsample is not None else None

    raw_depth = d.get("maxdepth", defaults.maxdepth)
    maxdepth = int(raw_depth) if raw_depth is not None else None

    raw_seed = d.get("random_state", defaults.random_state)
    random_state = int(raw_seed) if raw_seed is not None else None

    extra_options = d.get("extra_options", {})
    if not isinstance(extra_options, dict):
        raise PipelineError("model.pysr.extra_options must be an object")

    return PySRDefaults(
        niterations=int(d.get("niterations", defaults.niterations)),
        populations=int(d.get("populations", defaults.populations)),
        population_size=int(d.get("population_size", defaults.population_size)),
        ncycles_per_iteration=int(
            d.get("ncycles_per_iteration", defaults.ncycles_per_iteration)
        ),
        maxsize=int(d.get("maxsize", defaults.maxsize)),
        maxdepth=maxdepth,
        parsimony=float(d.get("parsimony", defaults.parsimony)),
        model_selection=str(d.get("model_selection", defaults.model_selection)),
        binary_operators=binary,
        unary_operators=unary,
        operator_costs=operator_costs,
        random_state=random_state,
        parallelism=d.get("parallelism", defaults.parallelism),
        deterministic=bool(d.get("deterministic", defaults.deterministic)),
        multi_output_strategy=strategy,
        max_candidates=max_candidates,
        fit_subsample=fit_subsample,
        extra_options=dict(extra_options),
    )


def _build_model(d: dict[str, Any]) -> ModelConfig:
    if not isinstance(d, dict):
        raise PipelineError("'model' must be an object")
    model_type = str(d.get("type", "mlp"))
    if model_type not in VALID_MODEL_TYPES:
        raise PipelineError(
            f"Unknown model.type '{model_type}'. Valid: {sorted(VALID_MODEL_TYPES)}"
        )
    return ModelConfig(
        type=model_type,
        mlp=_build_mlp_defaults(d.get("mlp", {})),
        lut=_build_lut_defaults(d.get("lut", {})),
        pysr=_build_pysr_defaults(d.get("pysr", {})),
    )


def _build_objective(d: dict[str, Any]) -> ObjectiveSpec:
    mode = str(d.get("mode", "single"))
    if mode not in VALID_OBJECTIVE_MODES:
        raise PipelineError(
            f"Unknown hpo.objective.mode '{mode}'. "
            f"Valid: {sorted(VALID_OBJECTIVE_MODES)}"
        )
    if mode == "multi":
        if "formula" in d:
            raise PipelineError(
                "hpo.objective.mode='multi' does not take a formula — multi-objective "
                "runs always optimise raw error and speedup."
            )
        return ObjectiveSpec(mode="multi", formula_name="", formula_k=0.0)

    formula = d.get("formula", {})
    if not isinstance(formula, dict):
        raise PipelineError("hpo.objective.formula must be an object")
    name = str(formula.get("name", "neg_error"))
    if name not in VALID_OBJECTIVE_NAMES:
        raise PipelineError(
            f"Unknown objective formula '{name}'. "
            f"Valid: {sorted(VALID_OBJECTIVE_NAMES)}"
        )
    return ObjectiveSpec(
        mode="single",
        formula_name=name,
        formula_k=float(formula.get("k", 50.0)),
    )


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


def _build_hpo(d: dict[str, Any]) -> HpoConfig:
    if not isinstance(d, dict):
        raise PipelineError("'hpo' must be an object")

    optimizer = str(d.get("optimizer", "wandb"))
    if optimizer not in VALID_OPTIMIZERS:
        raise PipelineError(
            f"Unknown hpo.optimizer '{optimizer}'. Valid: {sorted(VALID_OPTIMIZERS)}"
        )
    strategy = str(d.get("strategy", "bayes"))
    if strategy not in VALID_STRATEGIES:
        raise PipelineError(
            f"Unknown hpo.strategy '{strategy}'. Valid: {sorted(VALID_STRATEGIES)}"
        )
    trials = int(d.get("trials", 1))
    if trials < 1:
        raise PipelineError("hpo.trials must be >= 1")

    parameters = parse_parameters(d.get("parameters"))
    objective = _build_objective(d.get("objective", {}))
    constraints = ConstraintsSpec.from_dict(d.get("constraints"), objective.mode)

    ax_raw = d.get("ax", {})
    if ax_raw is not None and not isinstance(ax_raw, dict):
        raise PipelineError("hpo.ax must be an object when present")
    wandb_raw = d.get("wandb", {})
    if wandb_raw is not None and not isinstance(wandb_raw, dict):
        raise PipelineError("hpo.wandb must be an object when present")

    cfg = HpoConfig(
        optimizer=optimizer,
        strategy=strategy,
        trials=trials,
        parameters=parameters,
        objective=objective,
        constraints=constraints,
        ax=dict(ax_raw or {}),
        wandb=dict(wandb_raw or {}),
    )
    _validate_hpo(cfg)
    return cfg


def _validate_hpo(cfg: HpoConfig) -> None:
    if cfg.objective.mode == "multi" and cfg.optimizer != "ax":
        raise PipelineError(
            "hpo.objective.mode='multi' requires optimizer='ax'. "
            "W&B sweeps support only a single scalar objective."
        )
    if not cfg.constraints.empty and cfg.optimizer != "ax":
        raise PipelineError(
            "hpo.constraints require optimizer='ax'. "
            "W&B sweeps do not support outcome or parameter constraints."
        )
    if cfg.strategy == "grid" and cfg.optimizer != "wandb":
        raise PipelineError(
            "hpo.strategy='grid' requires optimizer='wandb'. "
            "Ax does not support grid search natively."
        )
    _validate_warm_start_trials(cfg)
    _validate_ax_generation(cfg)


def _validate_ax_generation(cfg: HpoConfig) -> None:
    """Validate optional ``hpo.ax`` generation-strategy knobs.

    ``initialization_budget`` sets the number of initialization trials (center +
    Sobol) before Bayesian optimization starts; ``initialization_random_seed``
    makes those Sobol draws reproducible. Both pass straight through to
    ``Client.configure_generation_strategy`` in the Ax backend.
    """
    budget = _optional_ax_int(cfg, "initialization_budget")
    if budget is not None and budget < 1:
        raise PipelineError("hpo.ax.initialization_budget must be >= 1.")
    seed = _optional_ax_int(cfg, "initialization_random_seed")
    if seed is not None and seed < 0:
        raise PipelineError("hpo.ax.initialization_random_seed must be >= 0.")


def _optional_ax_int(cfg: HpoConfig, key: str) -> int | None:
    """Read an optional non-bool int from the ``hpo.ax`` bag (Ax-only)."""
    if key not in cfg.ax or cfg.ax[key] is None:
        return None
    if cfg.optimizer != "ax":
        raise PipelineError(f"hpo.ax.{key} requires optimizer='ax'.")
    value = cfg.ax[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise PipelineError(f"hpo.ax.{key} must be an integer.")
    return value


def _validate_warm_start_trials(cfg: HpoConfig) -> None:
    """Validate optional ``hpo.ax.warm_start_trials`` seed parameterizations.

    Each seed is attached to Ax as an initial trial so BO has a hand-picked
    anchor (e.g. the smallest feasible architecture) when the constraint's
    feasible region is too small for Sobol to hit. Ax's ``attach_trial``
    requires a *complete* parameterization and silently accepts out-of-domain
    values, so both are checked here up front.
    """
    raw = cfg.ax.get("warm_start_trials")
    if raw is None:
        return
    if cfg.optimizer != "ax":
        raise PipelineError("hpo.ax.warm_start_trials requires optimizer='ax'.")
    if not isinstance(raw, list):
        raise PipelineError("hpo.ax.warm_start_trials must be a list of objects.")
    param_by_name = {p.name: p for p in cfg.parameters}
    if not param_by_name:
        raise PipelineError(
            "hpo.ax.warm_start_trials requires hpo.parameters to define a search space."
        )
    required = set(param_by_name)
    for idx, seed in enumerate(raw):
        if not isinstance(seed, dict):
            raise PipelineError(f"hpo.ax.warm_start_trials[{idx}] must be an object.")
        keys = set(seed)
        if keys != required:
            missing = sorted(required - keys)
            extra = sorted(keys - required)
            raise PipelineError(
                f"hpo.ax.warm_start_trials[{idx}] must specify exactly the tuned "
                f"parameters {sorted(required)} (Ax requires a complete "
                f"parameterization). missing={missing} unexpected={extra}"
            )
        for name, value in seed.items():
            param_by_name[name].validate_value(
                value, context=f"hpo.ax.warm_start_trials[{idx}].{name}"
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


def _build_frame_count(
    d: dict[str, Any], key: str, default: int, *, prefix: str
) -> int:
    value = int(d.get(key, default))
    minimum = 1 if key == "measurement_frames" else 0
    if value < minimum:
        raise PipelineError(f"{prefix}.{key} must be >= {minimum}, got {value}")
    return value


def _build_reference_evaluation(d: dict[str, Any]) -> ReferenceEvaluationConfig:
    if not isinstance(d, dict):
        raise PipelineError("'evaluation.reference' must be an object")
    return ReferenceEvaluationConfig(
        startup_frames=_build_frame_count(
            d, "startup_frames", 100, prefix="evaluation.reference"
        ),
        warmup_per_step=_build_frame_count(
            d, "warmup_per_step", 10, prefix="evaluation.reference"
        ),
        measurement_frames=_build_frame_count(
            d, "measurement_frames", 200, prefix="evaluation.reference"
        ),
        remeasure_after_sweep=bool(d.get("remeasure_after_sweep", False)),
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
        startup_frames=_build_frame_count(
            d, "startup_frames", 100, prefix="evaluation"
        ),
        warmup_per_step=_build_frame_count(
            d, "warmup_per_step", 10, prefix="evaluation"
        ),
        measurement_frames=_build_frame_count(
            d, "measurement_frames", 50, prefix="evaluation"
        ),
        reference=_build_reference_evaluation(d.get("reference", {})),
    )


def _build_checkpoint(d: dict[str, Any]) -> CheckpointConfig:
    if not isinstance(d, dict):
        raise PipelineError("'checkpoint' must be an object when present")
    base = float(d.get("base", 2.0))
    if base <= 1.0:
        raise PipelineError(
            f"checkpoint.base must be > 1.0 (log-spaced schedule), got {base}"
        )
    return CheckpointConfig(
        enabled=bool(d.get("enabled", False)),
        base=base,
    )


# ---------------------------------------------------------------------------
# Top-level parse + load
# ---------------------------------------------------------------------------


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

    if "hpo" not in raw:
        raise PipelineError("Config must include an 'hpo' section.")
    hpo_raw = raw["hpo"]
    if not isinstance(hpo_raw, dict):
        raise PipelineError("'hpo' must be an object.")

    sync_raw = raw.get("sync")
    if isinstance(sync_raw, dict):
        sync = SyncConfig(
            enabled=bool(sync_raw.get("enabled", True)),
            upload_dataset=bool(sync_raw.get("upload_dataset", False)),
            max_lut_upload_mb=float(sync_raw.get("max_lut_upload_mb", 30.0)),
        )
    else:
        sync = SyncConfig()

    profiling_raw = raw.get("profiling")
    if profiling_raw is None:
        profiling = ProfilingConfig()
    elif isinstance(profiling_raw, dict):
        cpu_level = str(profiling_raw.get("cpu_level", "off")).strip().lower()
        if cpu_level not in ("off", "coarse", "fine"):
            raise PipelineError(
                "'profiling.cpu_level' must be one of 'off', 'coarse', 'fine'; "
                f"got {cpu_level!r}"
            )
        profiling = ProfilingConfig(
            timestamps_enabled=bool(profiling_raw.get("timestamps_enabled", False)),
            log_per_step_to_wandb=bool(
                profiling_raw.get("log_per_step_to_wandb", True)
            ),
            max_regions=int(profiling_raw.get("max_regions", 256)),
            cpu_level=cpu_level,
        )
    else:
        raise PipelineError("'profiling' must be an object when present")

    checkpoint = _build_checkpoint(raw.get("checkpoint", {}))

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
        model=_build_model(raw.get("model", {})),
        hpo=_build_hpo(hpo_raw),
        logging=_build_logging(raw.get("logging", {})),
        evaluation=_build_evaluation(raw.get("evaluation", {})),
        sync=sync,
        profiling=profiling,
        checkpoint=checkpoint,
    )

    # Cross-section validation: some objectives bake in metric-specific math.
    if cfg.hpo.objective.mode == "single":
        _validate_objective_for_metric(
            cfg.hpo.objective.formula_name, cfg.evaluation.metric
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
        json.dumps(_to_serialisable(config), indent=2, default=str),
        encoding="utf-8",
    )


def _to_serialisable(config: PipelineConfig) -> dict[str, Any]:
    """Custom serialiser — handles the nested ParameterSpec / ConstraintsSpec
    which don't round-trip through ``asdict`` cleanly.
    """
    raw = asdict(config)
    raw["hpo"]["parameters"] = [p.to_dict() for p in config.hpo.parameters]
    raw["hpo"]["objective"] = config.hpo.objective.to_dict()
    raw["hpo"]["constraints"] = config.hpo.constraints.to_dict()

    # Re-attach per-operator costs to their operator entries so the dumped
    # config parses back into the same PySRDefaults (operator_costs is derived).
    pysr = raw["model"]["pysr"]
    costs = pysr.pop("operator_costs", {})
    for key in ("binary_operators", "unary_operators"):
        pysr[key] = [
            {"op": op, "cost": costs[op]} if op in costs else op for op in pysr[key]
        ]
    return raw
