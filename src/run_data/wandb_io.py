"""Local Weights & Biases artifact readers for run loading.

All functions degrade gracefully when ``wandb`` is not installed or the binary
files are missing, returning empty results rather than raising.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import DatasetStats, TrainingHistory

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


def has_local_training_data(wandb_dir: Path) -> bool:
    """Cheap check for whether any local W&B run dir exists for this run.

    Reads only the (cached) trial→run-dir map — tiny ``wandb-summary.json``
    files at most, never the loss-history protobuf. Used to decide whether the
    Training tab applies without paying for the full history parse.
    """
    return wandb_dir.exists() and bool(_build_trial_to_wandb_dir_map(wandb_dir))


def find_wandb_run_dir(wandb_dir: Path, trial_id: str) -> Path | None:
    """Locate the wandb run subdir for a trial, handling sweep / fixed / Ax layouts."""
    # Fast path: legacy sweep-style naming.
    matches = list(wandb_dir.glob(f"run-*-{trial_id}"))
    if matches:
        return matches[0]
    return _build_trial_to_wandb_dir_map(wandb_dir).get(trial_id)


def load_wandb_history(wandb_dir: Path, trial_id: str) -> TrainingHistory | None:
    """Parse per-epoch train/val loss from the local W&B protobuf binary."""
    run_subdir = find_wandb_run_dir(wandb_dir, trial_id)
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


def read_wandb_run_meta(wandb_dir: Path, trial_id: str) -> dict[str, str]:
    """Read entity and project name from the 'run' record in the W&B binary."""
    run_subdir = find_wandb_run_dir(wandb_dir, trial_id)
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


def fetch_wandb_run_names(entity: str, project: str, sweep_id: str) -> dict[str, str]:
    """Return {run_id: display_name} for all runs in the W&B sweep."""
    try:
        import wandb  # type: ignore[import]

        api = wandb.Api(timeout=15)
        sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
        return {run.id: run.name for run in sweep.runs}
    except Exception:
        return {}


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
            from wandb.proto import wandb_internal_pb2 as _pb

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
                try:
                    uniforms_used = json.loads(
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
                try:
                    samples = [
                        int(v)
                        for v in json.loads(
                            items["dataset/collection/samples_per_frame"]
                        )
                    ]
                except Exception:
                    pass
    finally:
        store.close()

    return itimes, samples


def load_dataset_stats(run_dir: Path) -> DatasetStats | None:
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
