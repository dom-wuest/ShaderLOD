"""Dataclasses describing surrogate pipeline run outputs.

This module holds only the data containers — no I/O, no framework imports — so
it can be imported from plotting code, dashboards and tests alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def _format_datetime(value: datetime | None) -> str:
    return "—" if value is None else value.strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class TrainingHistory:
    """Per-epoch train/validation loss curves read from the local W&B binary."""

    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    loss_metric: str = "L2Relative"

    @property
    def has_data(self) -> bool:
        return bool(self.epochs)


@dataclass
class TrialData:
    trial_id: str
    status: str  # "succeeded" | "constraint_violated" | "error"
    hparams: dict[str, Any]

    # Aggregate eval metrics (from summary.json + eval_report.json).
    # The scalar held here is whatever metric was configured (MSE or FLIP);
    # the metric name is available via the parent RunData's config.
    error_mean: float | None
    error_std: float | None
    error_min: float | None
    error_max: float | None
    metric_name: str | None
    speedup_ratio: float | None
    objective_score: (
        float | None
    )  # computed from objective formula; None for failed trials

    # Per-trajectory-step histories from eval_report.json
    # Each entry: {"correctness/step": int, "correctness/error": float} (older
    # runs may carry the legacy "correctness/mse" key — loader normalises it).
    correctness_history: list[dict[str, float]]
    # Each entry: {"perf/step": int, "perf/reference/mean_ms": float, ...}
    performance_history: list[dict[str, float]]

    training_history: TrainingHistory | None

    # Human-readable W&B run display name, e.g. "honest-sweep-5" (None if offline)
    wandb_run_name: str | None

    reference_image_path: Path | None
    inference_image_path: Path | None
    # GPU-side scalar error map written by the pipeline at image_trajectory_point
    # (1-channel float32 EXR). Currently produced only for FLIP runs.
    error_map_path: Path | None

    trial_dir: Path


@dataclass
class DatasetStats:
    collection_duration_s: float | None
    frames_rendered: int | None
    fan_in: int | None
    fan_out: int | None
    train_min: list[float]
    train_max: list[float]
    validation_min: list[float]
    validation_max: list[float]
    # Per-frame collection data (loaded from W&B logs; empty when not available)
    itimes_per_frame: list[float] = field(default_factory=list)
    samples_per_frame: list[int] = field(default_factory=list)


@dataclass
class RunData:
    run_id: str
    run_dir: Path
    shader_id: str
    target_function: str
    backend: str
    config: dict[str, Any]
    dataset_stats: DatasetStats | None
    best_trial_id: str | None
    trials: list[TrialData]
    # Hparam keys whose values differ across trials — drives the table columns.
    varied_hparam_keys: list[str]

    # W&B sweep metadata
    sweep_id: str | None
    wandb_entity: str | None
    wandb_project: str | None

    # HPO optimizer that drove the trials ("wandb" | "ax" | None for legacy runs).
    # When optimizer == "ax", sweep_id is a synthesized "ax-<run-id>" token, not
    # a real W&B sweep identifier; W&B run-name lookup is skipped accordingly.
    optimizer: str | None = None

    # HPO strategy ("bayes" | "random" | "grid") and objective mode
    # ("single" | "multi"), both read from hpo.{strategy,objective.mode}.
    strategy: str | None = None
    objective_mode: str | None = None
    # Run-level status: "succeeded" | "constraint_violated" | "error" (None for
    # legacy summaries without the field — callers fall back to the error field).
    status: str | None = None
    # Trial ids forming the feasible Pareto frontier (multi-objective only).
    pareto_trial_ids: list[str] = field(default_factory=list)
    # Active outcome constraints (new flat schema; None when inactive).
    speedup_min: float | None = None
    error_max: float | None = None
    score_min: float | None = None

    name: str | None = None
    experiment: str | None = None

    # Whether local W&B run dirs exist for this run (cheap, no protobuf parse).
    # Drives Training-tab visibility so the loss history can be parsed lazily.
    has_wandb_history: bool = False
    # Set once ``ensure_training_history`` has attempted the (lazy) parse, so
    # repeated Training-tab opens don't re-scan the protobufs.
    training_history_loaded: bool = False

    # PySR-only run statistics (sweep/pysr_stats.json). None for other backends
    # and for PySR runs predating this field. Keys: front_sizes,
    # hall_of_fame_total, exhaustive_combinations, candidates_rendered,
    # eval_pareto_size, est_expressions_searched, est_inputs.
    pysr_stats: dict[str, Any] | None = None


@dataclass
class SuiteIndexData:
    suite_id: str
    suite_dir: Path
    name: str
    started_at: datetime | None
    duration_s: float | None
    input_configs: list[str]
    total_planned_runs: int
    total_executed: int
    total_succeeded: int
    total_failed: int
    run_ids: list[str]
    # {key: {"name": str, "description": str | None, "source": str}}.
    # Empty for suites predating the experiment refactor.
    experiments: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class RunIndexData:
    run_id: str
    run_dir: Path
    shader_id: str
    target_function: str
    backend: str
    started_at: datetime | None
    total_duration_s: float | None
    status: str
    error_mean: float | None
    speedup_ratio_mean: float | None
    best_trial_id: str | None
    suite_id: str | None
    is_local: bool = True  # False for remote-only runs not yet downloaded
    objective_name: str | None = None
    objective_k: float = 50.0
    # Configured texture metric for this run (mse_gpu | mse_cpu | rmse_gpu |
    # rmse_cpu | mrse_gpu | mrse_cpu | flip_gpu | flip_cpu).
    # Read from the run's config; used by dashboards to label the active error metric.
    metric_name: str | None = None
    # HPO metadata pulled from the run's config.hpo block.
    optimizer: str | None = None  # "wandb" | "ax"
    strategy: str | None = None  # "bayes" | "random" | "grid"
    objective_mode: str | None = None  # "single" | "multi"
    # Active outcome constraints (new flat schema; None when inactive).
    speedup_min: float | None = None
    error_max: float | None = None
    score_min: float | None = None
    name: str | None = None
    experiment: str | None = None

    @property
    def started_at_label(self) -> str:
        return _format_datetime(self.started_at)


@dataclass
class OutputIndexData:
    output_dir: Path
    suites: list[SuiteIndexData]
    runs: list[RunIndexData]
    standalone_runs: list[RunIndexData]
    run_by_id: dict[str, RunIndexData]
