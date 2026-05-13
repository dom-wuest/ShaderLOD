"""Data loading utilities for surrogate pipeline run outputs.

Usage:
    from visualization.loader import load_run
    run = load_run("output/Xds3zN_2026-05-06_132443")
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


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
    status: str  # "succeeded" | "failed"
    hparams: dict[str, Any]

    # Aggregate eval metrics (from summary.json + eval_report.json)
    error_mean: float | None
    error_std: float | None
    error_min: float | None
    error_max: float | None
    speedup_ratio: float | None

    # Per-trajectory-step histories from eval_report.json
    # Each entry: {"correctness/step": int, "correctness/error": float}
    correctness_history: list[dict[str, float]]
    # Each entry: {"perf/step": int, "perf/reference/mean_ms": float, ...}
    performance_history: list[dict[str, float]]

    training_history: TrainingHistory | None

    # Human-readable W&B run display name, e.g. "honest-sweep-5" (None if offline)
    wandb_run_name: str | None

    reference_image_path: Path | None
    inference_image_path: Path | None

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


@dataclass
class SuiteIndexData:
    suite_id: str
    suite_dir: Path
    started_at: datetime | None
    duration_s: float | None
    input_configs: list[str]
    total_planned_runs: int
    total_executed: int
    total_succeeded: int
    total_failed: int
    run_ids: list[str]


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


_RUN_TIMESTAMP_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2}|\d{8})_(?P<time>\d{6})$")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_wandb_history(wandb_dir: Path, trial_id: str) -> TrainingHistory | None:
    """Parse per-epoch train/val loss from the local W&B protobuf binary."""
    matches = list(wandb_dir.glob(f"run-*-{trial_id}"))
    if not matches:
        return None

    wandb_files = list(matches[0].glob("*.wandb"))
    if not wandb_files:
        return None

    try:
        from wandb.proto import wandb_internal_pb2  # type: ignore[import]
        from wandb.sdk.internal.datastore import DataStore  # type: ignore[import]
    except ImportError:
        return None

    store = DataStore()
    store.open_for_scan(str(wandb_files[0]))

    epochs: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []

    try:
        while True:
            try:
                raw = store.scan_record()
            except (IndexError, AssertionError):
                # Corrupted or truncated .wandb file (e.g. trial still running);
                # return whatever history was collected so far.
                break
            if raw is None:
                break
            _, data = raw[0], raw[1]
            rec = wandb_internal_pb2.Record()
            try:
                rec.ParseFromString(data)
            except Exception:
                continue
            if rec.WhichOneof("record_type") != "history":
                continue
            # nested_key is a repeated field (list); value_json is already numeric.
            items = {
                i.nested_key[0]: i.value_json for i in rec.history.item if i.nested_key
            }
            if (
                "train/epoch" in items
                and "train/loss" in items
                and "validation/loss" in items
            ):
                epochs.append(int(items["train/epoch"]))
                train_losses.append(float(items["train/loss"]))
                val_losses.append(float(items["validation/loss"]))
    finally:
        store.close()

    return TrainingHistory(epochs=epochs, train_loss=train_losses, val_loss=val_losses)


def _read_wandb_run_meta(wandb_dir: Path, trial_id: str) -> dict[str, str]:
    """Read entity and project name from the 'run' record in the W&B binary."""
    matches = list(wandb_dir.glob(f"run-*-{trial_id}"))
    if not matches:
        return {}
    wandb_files = list(matches[0].glob("*.wandb"))
    if not wandb_files:
        return {}

    try:
        from wandb.proto import wandb_internal_pb2  # type: ignore[import]
        from wandb.sdk.internal.datastore import DataStore  # type: ignore[import]
    except ImportError:
        return {}

    store = DataStore()
    store.open_for_scan(str(wandb_files[0]))
    result: dict[str, str] = {}
    try:
        for _ in range(100):  # the run record appears near the beginning
            try:
                raw = store.scan_record()
            except (IndexError, AssertionError):
                break
            if raw is None:
                break
            _, data = raw[0], raw[1]
            rec = wandb_internal_pb2.Record()
            try:
                rec.ParseFromString(data)
            except Exception:
                continue
            if rec.WhichOneof("record_type") == "run":
                if rec.run.entity:
                    result["entity"] = rec.run.entity
                if rec.run.project:
                    result["project"] = rec.run.project
                break
    finally:
        store.close()
    return result


def _fetch_wandb_run_names(entity: str, project: str, sweep_id: str) -> dict[str, str]:
    """Return {run_id: display_name} for all runs in the W&B sweep.

    Fails silently (returns empty dict) if offline or credentials are missing.
    """
    try:
        import wandb  # type: ignore[import]

        api = wandb.Api(timeout=15)
        sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
        return {run.id: run.name for run in sweep.runs}
    except Exception:
        return {}


def _detect_varied_keys(trials: list[TrialData]) -> list[str]:
    """Return hparam keys whose values are not identical across all trials."""
    if len(trials) <= 1:
        return list(trials[0].hparams.keys()) if trials else []

    reference = trials[0].hparams
    return [
        key for key in reference if len({str(t.hparams.get(key)) for t in trials}) > 1
    ]


def _parse_datetime(text: str | None) -> datetime | None:
    if not text:
        return None

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass

    match = _RUN_TIMESTAMP_RE.search(text)
    if match is None:
        return None

    date_part = match.group("date")
    time_part = match.group("time")
    for fmt in ("%Y-%m-%d_%H%M%S", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(f"{date_part}_{time_part}", fmt)
        except ValueError:
            continue
    return None


def _load_dataset_stats(run_dir: Path) -> DatasetStats | None:
    stats_path = run_dir / "dataset" / "stats.json"
    if not stats_path.exists():
        return None

    with open(stats_path) as f:
        stats = json.load(f)

    train_stats = stats.get("train", {}) or {}
    validation_stats = stats.get("validation", {}) or {}

    def _as_float_list(value: Any) -> list[float]:
        if not isinstance(value, list):
            return []
        result: list[float] = []
        for item in value:
            try:
                result.append(float(item))
            except (TypeError, ValueError):
                result.append(float("nan"))
        return result

    extra = stats.get("extra", {})
    if not isinstance(extra, dict):
        extra = {}

    return DatasetStats(
        collection_duration_s=stats.get("collection_duration_s"),
        frames_rendered=extra.get("frames_rendered"),
        fan_in=stats.get("fan_in"),
        fan_out=stats.get("fan_out"),
        train_min=_as_float_list(train_stats.get("min")),
        train_max=_as_float_list(train_stats.get("max")),
        validation_min=_as_float_list(validation_stats.get("min")),
        validation_max=_as_float_list(validation_stats.get("max")),
    )


def _format_datetime(value: datetime | None) -> str:
    return "—" if value is None else value.strftime("%Y-%m-%d %H:%M:%S")


def _run_index_from_summary(run_dir: Path, summary: dict[str, Any]) -> RunIndexData:
    sweep = summary.get("sweep", {}) or {}
    trials = sweep.get("trials", []) or []
    best_trial_id = sweep.get("best_trial_id")
    best_trial = next(
        (trial for trial in trials if trial.get("trial_id") == best_trial_id), None
    )

    return RunIndexData(
        run_id=summary.get("run_id", run_dir.name),
        run_dir=run_dir,
        shader_id=summary.get("shader_id", "—"),
        target_function=summary.get("target_function", "—"),
        backend=summary.get("backend", "mlp"),
        started_at=_parse_datetime(run_dir.name),
        total_duration_s=summary.get("total_duration_s"),
        status="failure" if summary.get("error") else "success",
        error_mean=best_trial.get("error_mean") if best_trial else None,
        speedup_ratio_mean=best_trial.get("speedup_ratio_mean") if best_trial else None,
        best_trial_id=best_trial_id,
        suite_id=None,
    )


def _suite_index_from_summary(
    suite_dir: Path, summary: dict[str, Any]
) -> SuiteIndexData:
    run_ids = [
        run.get("run_id")
        for run in summary.get("runs", [])
        if isinstance(run, dict) and run.get("run_id")
    ]

    return SuiteIndexData(
        suite_id=summary.get("suite_id", suite_dir.name),
        suite_dir=suite_dir,
        started_at=_parse_datetime(summary.get("started_at") or suite_dir.name),
        duration_s=summary.get("duration_s"),
        input_configs=list(summary.get("input_configs", []) or []),
        total_planned_runs=int(summary.get("total_planned_runs", 0)),
        total_executed=int(summary.get("total_executed", 0)),
        total_succeeded=int(summary.get("total_succeeded", 0)),
        total_failed=int(summary.get("total_failed", 0)),
        run_ids=run_ids,
    )


def load_output_index(output_dir: str | Path) -> OutputIndexData:
    """Discover every run summary under an output directory.

    This scans for run folders with summary.json as well as suite_*/suite-*
    folders with suite_summary.json, then associates runs with their suite when
    suite metadata is available.
    """
    output_dir = Path(output_dir)

    suites: list[SuiteIndexData] = []
    suite_by_run_id: dict[str, str] = {}

    for suite_dir in sorted(output_dir.iterdir()):
        if not suite_dir.is_dir():
            continue
        if not (
            suite_dir.name.startswith("suite_") or suite_dir.name.startswith("suite-")
        ):
            continue

        suite_summary_path = suite_dir / "suite_summary.json"
        if not suite_summary_path.exists():
            continue

        with open(suite_summary_path) as f:
            summary = json.load(f)

        suite = _suite_index_from_summary(suite_dir, summary)
        suites.append(suite)
        for run_id in suite.run_ids:
            suite_by_run_id.setdefault(run_id, suite.suite_id)

    run_summaries: list[Path] = []
    for summary_path in output_dir.rglob("summary.json"):
        if summary_path.name != "summary.json":
            continue
        if summary_path.parent.name.startswith(
            "suite_"
        ) or summary_path.parent.name.startswith("suite-"):
            continue
        run_summaries.append(summary_path)

    runs: list[RunIndexData] = []
    for summary_path in sorted(run_summaries):
        with open(summary_path) as f:
            summary = json.load(f)

        run = _run_index_from_summary(summary_path.parent, summary)
        run.suite_id = suite_by_run_id.get(run.run_id)
        runs.append(run)

    runs.sort(
        key=lambda run: (
            run.started_at is None,
            run.started_at or datetime.min,
            run.run_id,
        ),
        reverse=True,
    )
    suites.sort(
        key=lambda suite: (
            suite.started_at is None,
            suite.started_at or datetime.min,
            suite.suite_id,
        ),
        reverse=True,
    )

    standalone_runs = [run for run in runs if run.suite_id is None]
    run_by_id = {run.run_id: run for run in runs}
    return OutputIndexData(
        output_dir=output_dir,
        suites=suites,
        runs=runs,
        standalone_runs=standalone_runs,
        run_by_id=run_by_id,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_run(run_dir: str | Path) -> RunData:
    """Load all data for a single pipeline run.

    Args:
        run_dir: Path to the run output directory
                 (e.g. ``output/Xds3zN_2026-05-06_132443``).

    Returns:
        :class:`RunData` with all trials populated.
    """
    run_dir = Path(run_dir)

    with open(run_dir / "summary.json") as f:
        summary = json.load(f)

    cfg_path = run_dir / "resolved_config.json"
    if not cfg_path.exists():
        cfg_path = run_dir / "config.json"
    with open(cfg_path) as f:
        config = json.load(f)

    dataset_stats = _load_dataset_stats(run_dir)

    wandb_dir = run_dir / "wandb"

    # ── Per-trial data ────────────────────────────────────────────────────
    trials: list[TrialData] = []
    for ts in summary.get("sweep", {}).get("trials", []):
        trial_id = ts["trial_id"]
        trial_dir = run_dir / "sweep" / "trials" / f"trial_{trial_id}"

        with open(trial_dir / "hparams.json") as f:
            hparams = json.load(f)

        correctness_history: list[dict] = []
        performance_history: list[dict] = []
        error_std = error_min = error_max = None

        eval_path = trial_dir / "eval_report.json"
        if eval_path.exists():
            with open(eval_path) as f:
                report = json.load(f)
            correctness_history = report.get("correctness_history", [])
            performance_history = report.get("performance_history", [])
            error_std = report.get("error_std")
            error_min = report.get("error_min")
            error_max = report.get("error_max")

        training_history: TrainingHistory | None = None
        if wandb_dir.exists():
            training_history = _load_wandb_history(wandb_dir, trial_id)
            if training_history is not None:
                training_history.loss_metric = hparams.get("loss", "L2Relative")

        ref_img = trial_dir / "reference.png"
        inf_img = trial_dir / "inference.png"

        trials.append(
            TrialData(
                trial_id=trial_id,
                status=ts.get("status", "unknown"),
                hparams=hparams,
                error_mean=ts.get("error_mean"),
                error_std=error_std,
                error_min=error_min,
                error_max=error_max,
                speedup_ratio=ts.get("speedup_ratio_mean"),
                correctness_history=correctness_history,
                performance_history=performance_history,
                training_history=training_history,
                wandb_run_name=None,  # filled in below
                reference_image_path=ref_img if ref_img.exists() else None,
                inference_image_path=inf_img if inf_img.exists() else None,
                trial_dir=trial_dir,
            )
        )

    # ── Sweep / W&B metadata ─────────────────────────────────────────────
    sweep_id: str | None = None
    sweep_id_file = run_dir / "sweep" / "sweep_id.txt"
    if sweep_id_file.exists():
        sweep_id = sweep_id_file.read_text().strip() or None

    wandb_entity: str | None = None
    wandb_project: str | None = None
    if wandb_dir.exists() and trials:
        meta = _read_wandb_run_meta(wandb_dir, trials[0].trial_id)
        wandb_entity = meta.get("entity")
        wandb_project = meta.get("project")

    if wandb_entity and wandb_project and sweep_id:
        run_names = _fetch_wandb_run_names(wandb_entity, wandb_project, sweep_id)
        for trial in trials:
            trial.wandb_run_name = run_names.get(trial.trial_id)

    return RunData(
        run_id=summary["run_id"],
        run_dir=run_dir,
        shader_id=summary["shader_id"],
        target_function=summary["target_function"],
        backend=summary.get("backend", "mlp"),
        config=config,
        dataset_stats=dataset_stats,
        best_trial_id=summary.get("sweep", {}).get("best_trial_id"),
        trials=trials,
        varied_hparam_keys=_detect_varied_keys(trials),
        sweep_id=sweep_id,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
    )
