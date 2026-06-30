"""Dataset collection / loading.

Either runs a fresh on-GPU collection (via :func:`training_loop.dataset.collect_dataset`)
or rebuilds buffers from a previously saved ``.npz``. In both cases the
result is dropped to ``<run>/dataset/dataset.npz`` and a small JSON stats
file so downstream backends never re-collect.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy
import wandb

from common.Logger import LogCategory
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from shader_parsing.types import FunctionInfo
from training_buffer.TrainingSampleBuffer import TrainingSampleBuffer
from training_loop.dataset import (
    DatasetCollectionConfig,
    collect_dataset,
)
from training_loop.sampling import TimeUniformSampler

from .config import DatasetConfig, PipelineConfig
from .errors import PipelineError
from .paths import RunPaths
from .runtime import log


_DTYPE_MAP: dict[str, spy.DataType] = {
    "float32": spy.DataType.float32,
    "float16": spy.DataType.float16,
}


@dataclass
class DatasetPayload:
    """Buffers + metadata handed to surrogate stages."""

    train_buffer: TrainingSampleBuffer
    validation_buffer: TrainingSampleBuffer
    train_array: np.ndarray
    validation_array: np.ndarray
    fan_in: int
    fan_out: int
    elem_size: int
    npz_path: Path
    stats_path: Path
    collected_fresh: bool
    collection_duration_s: float


def _resolve_buffer_dtype(name: str) -> spy.DataType:
    if name not in _DTYPE_MAP:
        raise PipelineError(
            f"Unsupported dataset buffer_dtype '{name}'. Use one of {list(_DTYPE_MAP)}."
        )
    return _DTYPE_MAP[name]


def _np_dtype_for(buffer_dtype: spy.DataType) -> np.dtype:
    return np.dtype(np.float16 if buffer_dtype == spy.DataType.float16 else np.float32)


def _filter_invalid_rows(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop rows containing any non-finite value (NaN, +Inf, -Inf).

    Returns the cleaned array and the number of rows that were dropped.
    """
    if arr.size == 0:
        return arr, 0
    valid_mask = np.isfinite(arr).all(axis=1)
    n_invalid = int((~valid_mask).sum())
    if n_invalid == 0:
        return arr, 0
    return arr[valid_mask], n_invalid


def _allocate_buffers(
    device: spy.Device,
    *,
    dtype: spy.DataType,
    elem_size: int,
    train_count: int,
    validation_count: int,
) -> tuple[TrainingSampleBuffer, TrainingSampleBuffer]:
    train = TrainingSampleBuffer(
        device=device, dtype=dtype, elem_size=elem_size, num_elems=train_count
    )
    validation = TrainingSampleBuffer(
        device=device, dtype=dtype, elem_size=elem_size, num_elems=validation_count
    )
    return train, validation


def _write_stats(
    *,
    paths: RunPaths,
    train: np.ndarray,
    validation: np.ndarray,
    fan_in: int,
    fan_out: int,
    target: FunctionInfo,
    collected_fresh: bool,
    collection_duration_s: float,
    filtering: dict[str, int],
    extra: dict[str, Any],
) -> Path:
    stats = {
        "fan_in": int(fan_in),
        "fan_out": int(fan_out),
        "elem_size": int(fan_in + fan_out),
        "train_samples": int(train.shape[0]),
        "validation_samples": int(validation.shape[0]),
        "target_function": target.name,
        "target_signature": target.signature(),
        "collected_fresh": bool(collected_fresh),
        "collection_duration_s": float(collection_duration_s),
        "filtering": filtering,
        "train": {
            "min": train.min(axis=0).tolist(),
            "mean": train.mean(axis=0).tolist(),
            "max": train.max(axis=0).tolist(),
        },
        "validation": {
            "min": validation.min(axis=0).tolist(),
            "mean": validation.mean(axis=0).tolist(),
            "max": validation.max(axis=0).tolist(),
        },
        "extra": extra,
    }
    out = paths.dataset / "stats.json"
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return out


def _load_existing_dataset(
    *,
    device: spy.Device,
    npz_path: Path,
    target: FunctionInfo,
    buffer_dtype: spy.DataType,
) -> tuple[TrainingSampleBuffer, TrainingSampleBuffer, np.ndarray, np.ndarray]:
    if not npz_path.is_file():
        raise PipelineError(f"dataset_path not found: {npz_path}")

    archive = np.load(npz_path)
    if "train" not in archive or "validation" not in archive:
        raise PipelineError(f"{npz_path} must contain 'train' and 'validation' arrays.")

    train = np.asarray(archive["train"])
    validation = np.asarray(archive["validation"])

    expected = target.total_floats
    if train.ndim != 2 or train.shape[1] != expected:
        raise PipelineError(
            f"Loaded train array shape {train.shape} does not match target "
            f"(elem_size={expected})."
        )
    if validation.ndim != 2 or validation.shape[1] != expected:
        raise PipelineError(
            f"Loaded validation array shape {validation.shape} does not match "
            f"target (elem_size={expected})."
        )

    np_dtype = _np_dtype_for(buffer_dtype)
    train = train.astype(np_dtype, copy=False)
    validation = validation.astype(np_dtype, copy=False)

    train_buffer, validation_buffer = _allocate_buffers(
        device,
        dtype=buffer_dtype,
        elem_size=expected,
        train_count=train.shape[0],
        validation_count=validation.shape[0],
    )
    train_buffer.copy_from_numpy(train)
    validation_buffer.copy_from_numpy(validation)
    return train_buffer, validation_buffer, train, validation


def _collect_fresh_dataset(
    *,
    device: spy.Device,
    pipeline_config: PipelineConfig,
    paths: RunPaths,
    shader_config: ShaderConfig,
    collection_shader_path: Path,
    target: FunctionInfo,
    dataset_config: DatasetConfig,
) -> tuple[
    TrainingSampleBuffer,
    TrainingSampleBuffer,
    np.ndarray,
    np.ndarray,
    float,
    dict[str, Any],
]:
    logger = log()
    buffer_dtype = _resolve_buffer_dtype(dataset_config.buffer_dtype)

    elem_size = target.total_floats
    if elem_size <= 0:
        raise PipelineError(
            f"Target '{target.name}' has elem_size={elem_size}; cannot collect dataset."
        )

    collect_renderer = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=pipeline_config.render.width,
        height=pipeline_config.render.height,
        slang_path_override=collection_shader_path,
    )

    sampler = TimeUniformSampler(
        resolution=(
            float(collect_renderer.width),
            float(collect_renderer.height),
            1.0,
        ),
        time_interval=dataset_config.time_interval,
        random_seed=dataset_config.random_seed,
    )

    collection_config = DatasetCollectionConfig(
        sample_shape=(elem_size,),
        train_samples=dataset_config.train_samples,
        validation_samples=dataset_config.validation_samples,
        buffer_dtype=buffer_dtype,
        buffer_name_prefix="tb",
        random_seed=dataset_config.random_seed,
        max_collection_renders=dataset_config.max_collection_renders,
        acceptance_probability=dataset_config.acceptance_probability,
        log_dataset_artifact=False,  # we save locally, not to W&B
    )

    wandb_cfg = pipeline_config.logging.wandb
    run_name = f"{paths.run_id}_dataset"

    logger.info(
        f"Collecting dataset: train={dataset_config.train_samples:,} "
        f"validation={dataset_config.validation_samples:,} elem_size={elem_size}",
        category=LogCategory.DATASET,
    )

    start = time.time()
    wandb_run_id: str | None = None
    with wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        mode=wandb_cfg.mode,
        dir=str(paths.root),
        name=run_name,
        tags=list(wandb_cfg.tags) + ["dataset-collection"],
        config={
            "stage": "dataset",
            "shader_id": pipeline_config.shader_id,
            "target_function": target.name,
        },
    ) as run:
        wandb_run_id = run.id
        collected = collect_dataset(
            device=device,
            run=run,
            renderer=collect_renderer,
            uniform_sampling_strategy=sampler,
            config=collection_config,
        )

    duration_s = time.time() - start

    train_array = collected.train_buffer.get_data()
    validation_array = collected.validation_buffer.get_data()

    extra = {
        "frames_rendered": int(collected.frames_rendered),
        "samples_per_frame_first_10": collected.samples_per_frame[:10],
        "acceptance_probability": float(dataset_config.acceptance_probability),
        "wandb_run_id": wandb_run_id,
        "wandb_run_name": run_name,
    }
    return (
        collected.train_buffer,
        collected.validation_buffer,
        train_array,
        validation_array,
        duration_s,
        extra,
    )


def prepare_dataset(
    *,
    device: spy.Device,
    pipeline_config: PipelineConfig,
    paths: RunPaths,
    shader_config: ShaderConfig,
    collection_shader_path: Path,
    target: FunctionInfo,
) -> DatasetPayload:
    """Collect or load the dataset and persist it under ``<run>/dataset/``."""
    logger = log()

    elem_size = target.total_floats
    fan_in = target.total_input_floats
    fan_out = target.total_output_floats

    if pipeline_config.dataset_path:
        npz_path = Path(pipeline_config.dataset_path).resolve()
        logger.info(
            f"Loading existing dataset from {npz_path}", category=LogCategory.DATASET
        )
        buffer_dtype = _resolve_buffer_dtype(
            pipeline_config.dataset.buffer_dtype
            if pipeline_config.dataset
            else "float32"
        )
        train_buffer, validation_buffer, train_array, validation_array = (
            _load_existing_dataset(
                device=device,
                npz_path=npz_path,
                target=target,
                buffer_dtype=buffer_dtype,
            )
        )
        collected_fresh = False
        duration_s = 0.0
        extra: dict[str, Any] = {"source_path": str(npz_path)}
    else:
        if pipeline_config.dataset is None:
            raise PipelineError(
                "Config has neither 'dataset' nor 'dataset_path' — "
                "cannot supply training data."
            )
        buffer_dtype = _resolve_buffer_dtype(pipeline_config.dataset.buffer_dtype)
        (
            train_buffer,
            validation_buffer,
            train_array,
            validation_array,
            duration_s,
            extra,
        ) = _collect_fresh_dataset(
            device=device,
            pipeline_config=pipeline_config,
            paths=paths,
            shader_config=shader_config,
            collection_shader_path=collection_shader_path,
            target=target,
            dataset_config=pipeline_config.dataset,
        )
        collected_fresh = True

    # Drop rows containing NaN/Inf so downstream stages and stats see only finite
    # numbers. Filtering both arrays and the GPU buffers keeps every consumer clean
    # (MLP reads the buffers; PySR/LUT read the numpy arrays).
    train_before = int(train_array.shape[0])
    val_before = int(validation_array.shape[0])
    train_array, n_train_invalid = _filter_invalid_rows(train_array)
    validation_array, n_val_invalid = _filter_invalid_rows(validation_array)

    if train_array.shape[0] == 0 or validation_array.shape[0] == 0:
        raise PipelineError(
            "All dataset rows in a split were invalid (NaN/Inf): "
            f"train {train_before}->{train_array.shape[0]}, "
            f"validation {val_before}->{validation_array.shape[0]}. Aborting run."
        )

    if n_train_invalid or n_val_invalid:
        logger.warn(
            f"Filtered invalid (NaN/Inf) dataset rows: "
            f"train {n_train_invalid:,}/{train_before:,}, "
            f"validation {n_val_invalid:,}/{val_before:,} dropped.",
            category=LogCategory.DATASET,
        )
        # Reallocate to the filtered size: TrainingSampleBuffer is fixed-size and
        # copy_from_numpy requires an exact (num_elems, elem_size) shape.
        np_dtype = _np_dtype_for(buffer_dtype)
        train_buffer, validation_buffer = _allocate_buffers(
            device,
            dtype=buffer_dtype,
            elem_size=elem_size,
            train_count=train_array.shape[0],
            validation_count=validation_array.shape[0],
        )
        train_buffer.copy_from_numpy(train_array.astype(np_dtype, copy=False))
        validation_buffer.copy_from_numpy(validation_array.astype(np_dtype, copy=False))

    filtering = {
        "train_samples_before": train_before,
        "train_invalid_rows": n_train_invalid,
        "validation_samples_before": val_before,
        "validation_invalid_rows": n_val_invalid,
    }

    # Persist locally so future runs can reuse via dataset_path.
    npz_out = paths.dataset / "dataset.npz"
    np.savez_compressed(npz_out, train=train_array, validation=validation_array)
    stats_out = _write_stats(
        paths=paths,
        train=train_array,
        validation=validation_array,
        fan_in=fan_in,
        fan_out=fan_out,
        target=target,
        collected_fresh=collected_fresh,
        collection_duration_s=duration_s,
        filtering=filtering,
        extra=extra,
    )

    logger.info(
        f"Dataset ready: {train_array.shape[0]:,} train / "
        f"{validation_array.shape[0]:,} validation rows -> {npz_out}",
        category=LogCategory.DATASET,
    )

    return DatasetPayload(
        train_buffer=train_buffer,
        validation_buffer=validation_buffer,
        train_array=train_array,
        validation_array=validation_array,
        fan_in=fan_in,
        fan_out=fan_out,
        elem_size=elem_size,
        npz_path=npz_out,
        stats_path=stats_out,
        collected_fresh=collected_fresh,
        collection_duration_s=duration_s,
    )
