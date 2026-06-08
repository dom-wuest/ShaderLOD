"""Data loading utilities for surrogate pipeline run outputs.

Usage:
    from visualization.loader import load_run
    run = load_run("output/runs/Xds3zN_diffuse_2026-05-06_132443_a1b2")
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from pipeline.objectives import build_objective  # noqa: E402


def extract_objective_dict(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``{name, k}`` from a config dict, supporting both schemas.

    New schema reads ``hpo.objective.formula``; legacy schema reads
    ``optimization.objective``. Multi-objective configs return None
    (no single-objective formula to score against).
    """
    hpo = config.get("hpo")
    if isinstance(hpo, dict):
        obj = hpo.get("objective") or {}
        if isinstance(obj, dict):
            if obj.get("mode") == "multi":
                return None
            formula = obj.get("formula") or {}
            if isinstance(formula, dict) and formula:
                return {
                    "name": str(formula.get("name") or "neg_error"),
                    "k": float(formula.get("k") or 50.0),
                }
    legacy = (config.get("optimization") or {}).get("objective") or {}
    if isinstance(legacy, dict) and legacy:
        return {
            "name": str(legacy.get("name") or "neg_error"),
            "k": float(legacy.get("k") or 50.0),
        }
    if isinstance(legacy, str) and legacy:
        return {"name": legacy, "k": 50.0}
    return None


def extract_model_section(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return ``(backend, defaults_dict)`` for the model section.

    Supports both new (``model.type``/``model.mlp``/``model.lut``) and
    legacy (``optimization.backend``/``optimization.model_defaults``/
    ``optimization.lut_defaults``) schemas.
    """
    model_section = config.get("model") or {}
    optimization = config.get("optimization") or {}
    backend = (model_section.get("type") or optimization.get("backend") or "").lower()
    if backend == "lut":
        defaults = model_section.get("lut") or optimization.get("lut_defaults") or {}
    elif backend == "mlp":
        defaults = model_section.get("mlp") or optimization.get("model_defaults") or {}
    else:
        defaults = {}
    return backend, defaults


# Optional sync support (zero mandatory dependency — module may not be installed)
try:
    from sync.orchestrator import RunSyncOrchestrator  # type: ignore[import]

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]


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
    # Configured texture metric for this run (mse_gpu | mse_cpu | flip_gpu | flip_cpu).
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


def _pick_error_value(d: dict[str, Any], suffix: str) -> Any:
    """Read `error_<suffix>` with a fallback to legacy `mse_<suffix>` key.

    Old summary.json / eval_report.json files written before the generic-error
    rename use mse_* keys. New writes use error_*. This shim keeps both readable.
    """
    val = d.get(f"error_{suffix}")
    if val is None:
        val = d.get(f"mse_{suffix}")
    return val


def _pick_trial_metric(ts: dict[str, Any], key: str) -> Any:
    """Read a trial metric from the new `metrics` sub-dict, fall back to legacy flat keys.

    The HPO refactor moved per-trial metrics under
    ``sweep.trials[i].metrics.{error,speedup,objective_score,...}``. Older runs
    stored them at the trial top level as ``error_mean`` / ``mse_mean`` /
    ``speedup_ratio_mean`` / ``objective_score``.
    """
    metrics = ts.get("metrics") or {}
    if key in metrics:
        return metrics[key]
    if key == "error":
        return (
            ts.get("error_mean")
            if ts.get("error_mean") is not None
            else ts.get("mse_mean")
        )
    if key == "speedup":
        return ts.get("speedup_ratio_mean")
    return ts.get(key)


_RUN_TIMESTAMP_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2}|\d{8})_(?P<time>\d{6})")
_RUN_ID_RE = re.compile(
    r"^(?P<shader>[A-Za-z0-9]+)_(?P<target>.+?)_(?P<date>\d{4}-\d{2}-\d{2}|\d{8})_\d{6}_[A-Za-z0-9]+$"
)


def _parse_run_id(run_id: str) -> dict[str, str]:
    """Extract shader_id and target_function from a run folder name.

    Expected format: <shader_id>_<target_function>_<YYYY-MM-DD>_<HHMMSS>_<hash>
    The date component acts as an anchor so target functions with underscores work.
    """
    match = _RUN_ID_RE.match(run_id)
    if match is None:
        return {}
    return {
        "shader_id": match.group("shader"),
        "target_function": match.group("target"),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_TRIAL_WANDB_DIR_CACHE: dict[Path, dict[str, Path]] = {}


def _build_trial_to_wandb_dir_map(wandb_dir: Path) -> dict[str, Path]:
    """Map ``trial_id`` → wandb run subdir for one run.

    W&B sweep agents name their dirs ``run-<ts>-<trial_id>``, so the legacy
    glob ``run-*-<trial_id>`` works. Fixed configs (no parameter sweep) and
    the Ax optimizer instead let W&B pick a random run id, so the trial
    can only be recovered from each run's ``wandb-summary.json`` field
    ``trial/id``. We build both sides here and cache per ``wandb_dir``.
    """
    if not wandb_dir.exists():
        return {}
    cached = _TRIAL_WANDB_DIR_CACHE.get(wandb_dir)
    if cached is not None:
        return cached

    mapping: dict[str, Path] = {}
    for run_subdir in wandb_dir.iterdir():
        if not run_subdir.is_dir() or not run_subdir.name.startswith("run-"):
            continue
        # Legacy: W&B sweep agent encodes trial_id as the run id suffix.
        suffix = run_subdir.name.rsplit("-", 1)[-1]
        if suffix.startswith("trial_"):
            mapping.setdefault(suffix, run_subdir)
            continue
        # Otherwise read the per-run summary for the trial/id we logged.
        summary_path = run_subdir / "files" / "wandb-summary.json"
        if not summary_path.exists():
            continue
        try:
            with open(summary_path) as f:
                summary = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        tid = summary.get("trial/id")
        if isinstance(tid, str) and tid:
            mapping.setdefault(tid, run_subdir)

    _TRIAL_WANDB_DIR_CACHE[wandb_dir] = mapping
    return mapping


def _find_wandb_run_dir(wandb_dir: Path, trial_id: str) -> Path | None:
    """Locate the wandb run subdir for a trial, handling sweep / fixed / Ax layouts."""
    # Fast path: legacy sweep-style naming.
    matches = list(wandb_dir.glob(f"run-*-{trial_id}"))
    if matches:
        return matches[0]
    return _build_trial_to_wandb_dir_map(wandb_dir).get(trial_id)


def _load_wandb_history(wandb_dir: Path, trial_id: str) -> TrainingHistory | None:
    """Parse per-epoch train/val loss from the local W&B protobuf binary."""
    run_subdir = _find_wandb_run_dir(wandb_dir, trial_id)
    if run_subdir is None:
        return None

    wandb_files = list(run_subdir.glob("*.wandb"))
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
    run_subdir = _find_wandb_run_dir(wandb_dir, trial_id)
    if run_subdir is None:
        return {}
    wandb_files = list(run_subdir.glob("*.wandb"))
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
        for _ in range(100):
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
    """Return {run_id: display_name} for all runs in the W&B sweep."""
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


def _load_dataset_wandb_data(
    wandb_dir: Path, wandb_run_id: str | None
) -> tuple[list[float], list[int]]:
    """Return (itimes_per_frame, samples_per_frame) from the dataset collection W&B run.

    Tries the run ID from stats.json first; falls back to the earliest run folder
    in wandb_dir (dataset collection is always the first run).
    """
    if not wandb_dir.exists():
        return [], []

    run_dir_path: Path | None = None

    # Try the stored run ID first.
    if wandb_run_id:
        matches = list(wandb_dir.glob(f"run-*-{wandb_run_id}"))
        if matches:
            run_dir_path = matches[0]

    # Fall back to the earliest folder by name (timestamp-sorted).
    if run_dir_path is None:
        candidates = sorted(
            [p for p in wandb_dir.iterdir() if p.is_dir() and p.name.startswith("run-")]
        )
        if candidates:
            run_dir_path = candidates[0]

    if run_dir_path is None:
        return [], []

    wandb_files = list(run_dir_path.glob("*.wandb"))
    if not wandb_files:
        return [], []

    try:
        from wandb.proto import wandb_internal_pb2  # type: ignore[import]
        from wandb.sdk.internal.datastore import DataStore  # type: ignore[import]
    except ImportError:
        return [], []

    store = DataStore()
    store.open_for_scan(str(wandb_files[0]))

    itimes: list[float] = []
    samples: list[int] = []

    try:
        while True:
            try:
                raw = store.scan_record()
            except (IndexError, AssertionError):
                break
            if raw is None:
                break
            _, data = raw[0], raw[1]
            from wandb.proto import wandb_internal_pb2 as _pb  # noqa: F811

            rec = _pb.Record()
            try:
                rec.ParseFromString(data)
            except Exception:
                continue
            if rec.WhichOneof("record_type") != "history":
                continue
            items = {
                i.nested_key[0]: i.value_json for i in rec.history.item if i.nested_key
            }
            if "dataset/collection/uniforms_used" in items:
                import json as _json

                try:
                    uniforms_used = _json.loads(
                        items["dataset/collection/uniforms_used"]
                    )
                    itimes = [
                        float(u["iTime"])
                        for u in uniforms_used
                        if isinstance(u, dict) and "iTime" in u
                    ]
                except Exception:
                    pass
            if "dataset/collection/samples_per_frame" in items:
                import json as _json

                try:
                    samples = [
                        int(v)
                        for v in _json.loads(
                            items["dataset/collection/samples_per_frame"]
                        )
                    ]
                except Exception:
                    pass
    finally:
        store.close()

    return itimes, samples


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

    wandb_run_id: str | None = extra.get("wandb_run_id")
    itimes, samples = _load_dataset_wandb_data(run_dir / "wandb", wandb_run_id)

    return DatasetStats(
        collection_duration_s=stats.get("collection_duration_s"),
        frames_rendered=extra.get("frames_rendered"),
        fan_in=stats.get("fan_in"),
        fan_out=stats.get("fan_out"),
        train_min=_as_float_list(train_stats.get("min")),
        train_max=_as_float_list(train_stats.get("max")),
        validation_min=_as_float_list(validation_stats.get("min")),
        validation_max=_as_float_list(validation_stats.get("max")),
        itimes_per_frame=itimes,
        samples_per_frame=samples,
    )


def _format_datetime(value: datetime | None) -> str:
    return "—" if value is None else value.strftime("%Y-%m-%d %H:%M:%S")


def _read_constraints(
    hpo_cfg: Any,
) -> tuple[float | None, float | None, float | None]:
    """Read the flat outcome constraints (speedup_min, error_max, score_min).

    Defensive: reads the three optional floats directly so legacy/odd configs
    can't raise. Returns (None, None, None) when no constraints are set.
    """
    if not isinstance(hpo_cfg, dict):
        return None, None, None
    cons = hpo_cfg.get("constraints") or {}
    if not isinstance(cons, dict):
        return None, None, None

    def _f(key: str) -> float | None:
        v = cons.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v)

    return _f("speedup_min"), _f("error_max"), _f("score_min")


def _resolve_run_status(summary: dict[str, Any]) -> str:
    """Run-level status with backward compatibility.

    Prefers the new top-level ``status`` ("succeeded" | "constraint_violated" |
    "error"); falls back to the legacy error-field derivation for summaries
    written before run-level status existed.
    """
    status = summary.get("status")
    if isinstance(status, str) and status:
        return status
    return "error" if summary.get("error") else "succeeded"


def _run_index_from_summary(run_dir: Path, summary: dict[str, Any]) -> RunIndexData:
    sweep = summary.get("sweep", {}) or {}
    trials = sweep.get("trials", []) or []

    # Read objective from config file (needed to pick the correct best trial).
    objective_name = "neg_error"
    objective_k = 50.0
    metric_name: str | None = None
    strategy: str | None = None
    objective_mode: str | None = None
    speedup_min: float | None = None
    error_max: float | None = None
    score_min: float | None = None
    optimizer_from_cfg: str | None = None
    for cfg_name in ("resolved_config.json", "config.json"):
        cfg_path = run_dir / cfg_name
        if cfg_path.exists():
            try:
                with open(cfg_path) as _f:
                    cfg = json.load(_f)
                objective_raw = extract_objective_dict(cfg)
                if objective_raw:
                    objective_name = str(objective_raw.get("name") or "neg_error")
                    objective_k = float(objective_raw.get("k") or 50.0)
                eval_cfg = cfg.get("evaluation") or {}
                if isinstance(eval_cfg.get("metric"), str):
                    metric_name = eval_cfg["metric"]
                hpo_cfg = cfg.get("hpo") or {}
                if isinstance(hpo_cfg.get("optimizer"), str):
                    optimizer_from_cfg = hpo_cfg["optimizer"]
                if isinstance(hpo_cfg.get("strategy"), str):
                    strategy = hpo_cfg["strategy"]
                obj_cfg = hpo_cfg.get("objective") or {}
                if isinstance(obj_cfg.get("mode"), str):
                    objective_mode = obj_cfg["mode"]
                speedup_min, error_max, score_min = _read_constraints(hpo_cfg)
            except Exception:
                pass
            break

    # Find best trial using objective scores (compute when not stored).
    best_trial: dict[str, Any] | None = None
    best_score: float | None = None

    for trial in trials:
        if trial.get("status") != "succeeded":
            continue
        obj = _pick_trial_metric(trial, "objective_score")
        if obj is None:
            error = _pick_trial_metric(trial, "error")
            speedup = _pick_trial_metric(trial, "speedup")
            if error is not None and speedup is not None:
                try:
                    obj = build_objective(objective_name, {"k": objective_k}).evaluate(
                        float(error), float(speedup)
                    )
                except Exception:
                    pass
        if obj is None:
            continue
        if best_score is None or obj > best_score:
            best_score = obj
            best_trial = trial

    # Fall back to the stored best_trial_id if objective computation failed.
    if best_trial is None:
        stored_best_id = sweep.get("best_trial_id")
        best_trial = next(
            (t for t in trials if t.get("trial_id") == stored_best_id), None
        )

    return RunIndexData(
        run_id=summary.get("run_id", run_dir.name),
        run_dir=run_dir,
        shader_id=summary.get("shader_id", "—"),
        target_function=summary.get("target_function", "—"),
        backend=summary.get("backend", "mlp"),
        started_at=_parse_datetime(run_dir.name),
        total_duration_s=summary.get("total_duration_s"),
        status=_resolve_run_status(summary),
        error_mean=_pick_trial_metric(best_trial, "error") if best_trial else None,
        speedup_ratio_mean=_pick_trial_metric(best_trial, "speedup")
        if best_trial
        else None,
        best_trial_id=best_trial.get("trial_id") if best_trial else None,
        suite_id=summary.get("suite_id"),
        is_local=True,
        objective_name=objective_name,
        objective_k=objective_k,
        metric_name=metric_name,
        optimizer=optimizer_from_cfg or summary.get("optimizer"),
        strategy=strategy,
        objective_mode=objective_mode,
        speedup_min=speedup_min,
        error_max=error_max,
        score_min=score_min,
        name=summary.get("name"),
        experiment=summary.get("experiment"),
    )


def _run_index_from_remote(meta: Any, local_run_dir: Path) -> RunIndexData:
    """Build a lightweight RunIndexData for a remote-only run (not yet downloaded)."""
    run_id = meta.run_id
    started_at = _parse_datetime(run_id) or meta.last_modified
    parsed = _parse_run_id(run_id)
    return RunIndexData(
        run_id=run_id,
        run_dir=local_run_dir,
        shader_id=parsed.get("shader_id", "—"),
        target_function=parsed.get("target_function", "—"),
        backend="—",
        started_at=started_at,
        total_duration_s=None,
        status="remote",
        error_mean=None,
        speedup_ratio_mean=None,
        best_trial_id=None,
        suite_id=None,
        is_local=False,
    )


def _suite_index_from_summary(
    suite_dir: Path, summary: dict[str, Any]
) -> SuiteIndexData:
    # Prefer the explicit run_ids list; fall back to extracting from runs[].
    run_ids = list(summary.get("run_ids") or [])
    if not run_ids:
        run_ids = [
            run.get("run_id")
            for run in summary.get("runs", [])
            if isinstance(run, dict) and run.get("run_id")
        ]

    experiments = summary.get("experiments")
    if not isinstance(experiments, dict):
        # Fallback: the experiments block lives in suite_status.json on older
        # suites that ran before the suite_summary.json embedding was added.
        status_path = suite_dir / "suite_status.json"
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(status.get("experiments"), dict):
                    experiments = status["experiments"]
            except Exception:
                pass
    if not isinstance(experiments, dict):
        experiments = {}

    return SuiteIndexData(
        suite_id=summary.get("suite_id", suite_dir.name),
        suite_dir=suite_dir,
        name=summary.get("name", suite_dir.name),
        started_at=_parse_datetime(summary.get("started_at") or suite_dir.name),
        duration_s=summary.get("duration_s"),
        input_configs=list(summary.get("input_configs", []) or []),
        total_planned_runs=int(summary.get("total_planned_runs", 0)),
        total_executed=int(summary.get("total_executed", 0)),
        total_succeeded=int(summary.get("total_succeeded", 0)),
        total_failed=int(summary.get("total_failed", 0)),
        run_ids=run_ids,
        experiments=experiments,
    )


def load_output_index(
    output_dir: str | Path,
    orchestrator: Any = None,  # RunSyncOrchestrator | None
) -> OutputIndexData:
    """Discover every run summary under an output directory.

    Scans ``output_dir/runs/`` for run summaries and ``output_dir/suites/``
    for suite manifests.  If *orchestrator* is provided, remote-only runs from
    B2 are merged into the index with ``is_local=False``.
    """
    output_dir = Path(output_dir)
    runs_dir = output_dir / "runs"
    suites_dir = output_dir / "suites"

    # ── Sync remote suite manifests at startup ────────────────────────────────
    # Suite manifests are small JSON files; syncing them ensures remote runs can
    # be associated with their suites and won't appear as orphaned on startup.
    if orchestrator is not None:
        try:
            remote_suites = orchestrator.list_remote_suites()
            for remote_suite in remote_suites:
                local_manifest = (
                    suites_dir / remote_suite.suite_id / "suite_summary.json"
                )
                if not local_manifest.exists():
                    try:
                        orchestrator.ensure_suite_local(remote_suite.suite_id)
                    except Exception:
                        pass
                elif remote_suite.last_modified is not None:
                    local_mtime = datetime.fromtimestamp(
                        local_manifest.stat().st_mtime, tz=timezone.utc
                    )
                    if remote_suite.last_modified > local_mtime:
                        try:
                            orchestrator.refresh_suite_local(remote_suite.suite_id)
                        except Exception:
                            pass
        except Exception:
            pass

    # ── Suites ───────────────────────────────────────────────────────────────
    suites: list[SuiteIndexData] = []
    suite_by_run_id: dict[str, str] = {}

    if suites_dir.exists():
        for suite_dir in sorted(suites_dir.iterdir()):
            if not suite_dir.is_dir():
                continue
            suite_summary_path = suite_dir / "suite_summary.json"
            if not suite_summary_path.exists():
                continue
            try:
                with open(suite_summary_path) as f:
                    summary = json.load(f)
                suite = _suite_index_from_summary(suite_dir, summary)
                suites.append(suite)
                for run_id in suite.run_ids:
                    suite_by_run_id.setdefault(run_id, suite.suite_id)
            except Exception:
                pass

    # ── Local runs ───────────────────────────────────────────────────────────
    runs: list[RunIndexData] = []
    local_run_ids: set[str] = set()

    if runs_dir.exists():
        for summary_path in sorted(runs_dir.glob("*/summary.json")):
            run_dir = summary_path.parent
            # Skip nested summaries (e.g. sweep/trials/trial_X/summary.json)
            if run_dir.parent != runs_dir:
                continue
            try:
                with open(summary_path) as f:
                    summary = json.load(f)
                run = _run_index_from_summary(run_dir, summary)
                run.suite_id = suite_by_run_id.get(run.run_id, run.suite_id)
                runs.append(run)
                local_run_ids.add(run.run_id)
            except Exception:
                pass

    # ── Remote-only runs ─────────────────────────────────────────────────────
    if orchestrator is not None:
        try:
            remote_metas = orchestrator.list_remote_runs()
        except Exception:
            remote_metas = []

        for meta in remote_metas:
            if meta.run_id in local_run_ids:
                continue  # already have it locally
            remote_entry = _run_index_from_remote(meta, runs_dir / meta.run_id)
            remote_entry.suite_id = suite_by_run_id.get(meta.run_id)
            runs.append(remote_entry)

    # ── Sort ─────────────────────────────────────────────────────────────────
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
                 (e.g. ``output/runs/Xds3zN_diffuse_2026-05-06_132443_a1b2``).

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

    # ── Objective config ──────────────────────────────────────────────────
    # New schema: hpo.objective.{mode, formula:{name,k}}.
    # Legacy schema (read-only fallback): optimization.objective.{name,k}.
    hpo_cfg = config.get("hpo") or {}
    objective_cfg = (
        hpo_cfg.get("objective") if isinstance(hpo_cfg, dict) else {}
    ) or {}
    formula_raw = objective_cfg.get("formula") or {}
    if isinstance(formula_raw, dict) and formula_raw:
        objective_name = str(formula_raw.get("name") or "neg_error")
        objective_k = float(formula_raw.get("k") or 50.0)
    elif isinstance(objective_cfg, dict) and objective_cfg.get("mode") == "multi":
        # Multi-objective: no scalar formula. The dashboard treats this as
        # "no per-trial objective score" — handled downstream.
        objective_name = "neg_error"
        objective_k = 50.0
    else:
        # Legacy fallback for resolved_config.json files written by older runs.
        opt_cfg = config.get("optimization", {}) or {}
        legacy_obj = opt_cfg.get("objective") or {}
        if isinstance(legacy_obj, dict):
            objective_name = str(legacy_obj.get("name") or "neg_error")
            objective_k = float(legacy_obj.get("k") or 50.0)
        else:
            objective_name = str(legacy_obj) if legacy_obj else "neg_error"
            objective_k = 50.0

    # ── Per-trial data ────────────────────────────────────────────────────
    trials: list[TrialData] = []
    for ts in summary.get("sweep", {}).get("trials", []):
        trial_id = ts["trial_id"]
        dir_name = trial_id if trial_id.startswith("trial_") else f"trial_{trial_id}"
        trial_dir = run_dir / "sweep" / "trials" / dir_name

        # MLP/LUT trials write hparams.json; PySR trials write candidate.json
        # (one Pareto expression per trial). Flatten whichever is present into
        # the hparams dict so the trial table has useful per-trial columns.
        hparams_path = trial_dir / "hparams.json"
        candidate_path = trial_dir / "candidate.json"
        if hparams_path.exists():
            with open(hparams_path) as f:
                hparams = json.load(f)
        elif candidate_path.exists():
            with open(candidate_path) as f:
                cand = json.load(f)
            equations = [o.get("equation", "") for o in cand.get("outputs", [])]
            hparams = {
                "complexity": cand.get("total_complexity"),
                "data_loss": cand.get("total_loss"),
                "equation": " | ".join(equations),
            }
        else:
            hparams = {}

        correctness_history: list[dict] = []
        performance_history: list[dict] = []
        error_std = error_min = error_max = None
        metric_name: str | None = None

        eval_path = trial_dir / "eval_report.json"
        if eval_path.exists():
            with open(eval_path) as f:
                report = json.load(f)
            correctness_history = report.get("correctness_history", [])
            performance_history = report.get("performance_history", [])
            error_std = _pick_error_value(report, "std")
            error_min = _pick_error_value(report, "min")
            error_max = _pick_error_value(report, "max")
            metric_name = report.get("metric_name")

        training_history: TrainingHistory | None = None
        if wandb_dir.exists():
            training_history = _load_wandb_history(wandb_dir, trial_id)
            if training_history is not None:
                training_history.loss_metric = hparams.get("loss", "L2Relative")

        def _pick_image(stem: str) -> Path:
            exr = trial_dir / f"{stem}.exr"
            return exr if exr.exists() else trial_dir / f"{stem}.png"

        ref_img = _pick_image("reference")
        inf_img = _pick_image("inference")
        error_map_exr = trial_dir / "error_map.exr"
        error_map_path: Path | None = error_map_exr if error_map_exr.exists() else None

        trial_error = _pick_trial_metric(ts, "error")
        trial_speedup = _pick_trial_metric(ts, "speedup")

        # Read stored objective_score; compute from metrics when absent (old runs).
        obj_score: float | None = _pick_trial_metric(ts, "objective_score")
        if obj_score is None and trial_error is not None and trial_speedup is not None:
            try:
                obj_score = build_objective(
                    objective_name, {"k": objective_k}
                ).evaluate(float(trial_error), float(trial_speedup))
            except Exception:
                obj_score = None

        trials.append(
            TrialData(
                trial_id=trial_id,
                status=ts.get("status", "unknown"),
                hparams=hparams,
                error_mean=trial_error,
                error_std=error_std,
                error_min=error_min,
                error_max=error_max,
                metric_name=metric_name,
                speedup_ratio=trial_speedup,
                objective_score=obj_score,
                correctness_history=correctness_history,
                performance_history=performance_history,
                training_history=training_history,
                wandb_run_name=None,  # filled in below
                reference_image_path=ref_img if ref_img.exists() else None,
                inference_image_path=inf_img if inf_img.exists() else None,
                error_map_path=error_map_path,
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

    optimizer = summary.get("optimizer") or summary.get("sweep", {}).get("optimizer")

    # Only resolve W&B run names from a real W&B sweep id. Ax-driven runs use
    # a synthesised "ax-<run-id>" token in sweep_id_file; the W&B API would
    # return 404 for it, so skip the lookup.
    is_real_wandb_sweep = bool(
        sweep_id and not sweep_id.startswith("ax-") and optimizer != "ax"
    )
    if wandb_entity and wandb_project and sweep_id and is_real_wandb_sweep:
        run_names = _fetch_wandb_run_names(wandb_entity, wandb_project, sweep_id)
        for trial in trials:
            trial.wandb_run_name = run_names.get(trial.trial_id)

    # Recompute best_trial_id from objective scores (all objectives are maximised).
    scored = [
        t for t in trials if t.objective_score is not None and t.status == "succeeded"
    ]
    if scored:
        best_trial_id: str | None = max(
            scored,
            key=lambda t: t.objective_score,  # type: ignore[arg-type]
        ).trial_id
    else:
        best_trial_id = summary.get("sweep", {}).get("best_trial_id")

    _constraints = _read_constraints(hpo_cfg)

    return RunData(
        run_id=summary["run_id"],
        run_dir=run_dir,
        shader_id=summary["shader_id"],
        target_function=summary["target_function"],
        backend=summary.get("backend", "mlp"),
        config=config,
        dataset_stats=dataset_stats,
        best_trial_id=best_trial_id,
        trials=trials,
        varied_hparam_keys=_detect_varied_keys(trials),
        sweep_id=sweep_id,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        optimizer=optimizer,
        strategy=hpo_cfg.get("strategy") if isinstance(hpo_cfg, dict) else None,
        objective_mode=objective_cfg.get("mode")
        if isinstance(objective_cfg, dict)
        else None,
        status=_resolve_run_status(summary),
        pareto_trial_ids=[
            str(t) for t in (summary.get("sweep", {}).get("pareto_trial_ids") or [])
        ],
        speedup_min=_constraints[0],
        error_max=_constraints[1],
        score_min=_constraints[2],
        name=summary.get("name") or config.get("name"),
        experiment=summary.get("experiment") or config.get("experiment"),
    )
