from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy
import wandb

from renderer.Renderer import FragmentRenderer
from training_buffer.AtomicTrainingSampleBuffer import (
    AtomicTrainingSampleBuffer,
    AtomicTrainingSampleBufferAttachment,
)
from training_buffer.TrainingSampleBuffer import TrainingSampleBuffer
from training_loop.sampling import (
    UniformSamplingCallable,
    UniformSamplingStrategy,
    sample_uniforms,
)


@dataclass
class DatasetCollectionConfig:
    """Configuration for one-time dataset collection."""

    sample_shape: tuple[int, ...]
    train_samples: int
    validation_samples: int
    buffer_dtype: spy.DataType = spy.DataType.float32
    buffer_name_prefix: str = "tb"
    random_seed: int = 12345
    max_collection_renders: int = 10_000
    log_dataset_artifact: bool = True
    dataset_artifact_name: str = "training-dataset"
    # Per-sample acceptance probability applied in the collection shader.
    # 1.0 accepts everything; lower values reject samples so more frames render
    # to fill the buffer. Seeded with random_seed for reproducibility.
    acceptance_probability: float = 1.0


@dataclass
class CollectedDataset:
    """Result of one-time dataset collection and split."""

    train_buffer: TrainingSampleBuffer
    validation_buffer: TrainingSampleBuffer
    train_sample_count: int
    validation_sample_count: int
    collection_duration_s: float
    frames_rendered: int
    uniforms_used: list[dict[str, Any]]
    samples_per_frame: list[int]


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _log_dataset_artifact(
    *,
    run: wandb.Run,
    artifact_name: str,
    train_samples: np.ndarray,
    validation_samples: np.ndarray,
) -> None:
    artifact = wandb.Artifact(name=f"{artifact_name}-{run.id}", type="dataset")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as temp_file:
            temp_path = Path(temp_file.name)

        np.savez_compressed(
            temp_path,
            training_samples=train_samples,
            validation_samples=validation_samples,
        )

        artifact.add_file(str(temp_path), name="samples.npz")
        run.log_artifact(artifact)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _validate_config(config: DatasetCollectionConfig) -> int:
    if len(config.sample_shape) == 0:
        raise ValueError("sample_shape must have at least one dimension")
    if any(int(v) <= 0 for v in config.sample_shape):
        raise ValueError("all sample_shape dimensions must be > 0")
    if config.train_samples <= 0:
        raise ValueError("train_samples must be > 0")
    if config.validation_samples <= 0:
        raise ValueError("validation_samples must be > 0")
    if config.max_collection_renders <= 0:
        raise ValueError("max_collection_renders must be > 0")

    sample_elem_size = int(np.prod(config.sample_shape))
    if sample_elem_size <= 0:
        raise ValueError("sample_shape product must be > 0")

    return sample_elem_size


def _shuffle_and_split_samples(
    *,
    samples: np.ndarray,
    train_samples: int,
    validation_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle pooled samples once and split into train/validation arrays."""
    total_samples = int(train_samples + validation_samples)
    if samples.shape[0] < total_samples:
        raise ValueError(
            f"samples has only {samples.shape[0]} rows, expected at least {total_samples}"
        )

    permutation = rng.permutation(total_samples)
    shuffled_samples = samples[:total_samples][permutation]
    train_split = shuffled_samples[:train_samples].copy()
    validation_split = shuffled_samples[
        train_samples : train_samples + validation_samples
    ].copy()
    return train_split, validation_split


def collect_dataset(
    *,
    device: spy.Device,
    run: wandb.Run,
    renderer: FragmentRenderer,
    uniform_sampling_strategy: UniformSamplingStrategy | UniformSamplingCallable,
    config: DatasetCollectionConfig,
) -> CollectedDataset:
    """Collect one pooled dataset and split it into fixed train/validation buffers.

    The collection stage uses `AtomicTrainingSampleBuffer` for concurrent GPU
    append, then shuffles and splits samples into two `TrainingSampleBuffer`
    instances used by training/evaluation.
    """

    sample_elem_size = _validate_config(config)
    total_samples = int(config.train_samples + config.validation_samples)

    try:
        collector_buffer = AtomicTrainingSampleBuffer(
            device=device,
            dtype=config.buffer_dtype,
            elem_size=sample_elem_size,
            num_elems=total_samples,
        )
        train_buffer = TrainingSampleBuffer(
            device=device,
            dtype=config.buffer_dtype,
            elem_size=sample_elem_size,
            num_elems=int(config.train_samples),
        )
        validation_buffer = TrainingSampleBuffer(
            device=device,
            dtype=config.buffer_dtype,
            elem_size=sample_elem_size,
            num_elems=int(config.validation_samples),
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to allocate dataset buffers on GPU. "
            "Requested dataset does not fit in available GPU memory."
        ) from exc

    attachment = AtomicTrainingSampleBufferAttachment(
        collector_buffer,
        name_prefix=config.buffer_name_prefix,
        acceptance_probability=config.acceptance_probability,
        seed=config.random_seed,
    )

    uniforms_used: list[dict[str, Any]] = []
    samples_per_frame: list[int] = []

    collector_buffer.clear()
    render_index = 0
    start = time.time()

    renderer.attach(attachment)
    try:
        while collector_buffer.get_count() < total_samples:
            if render_index >= config.max_collection_renders:
                raise RuntimeError(
                    "Unable to collect requested dataset within max_collection_renders. "
                    f"Collected {collector_buffer.get_count()} / {total_samples}"
                )

            before_count = collector_buffer.get_count()
            uniforms = sample_uniforms(
                uniform_sampling_strategy,
                phase="dataset_collect",
                epoch=0,
                render_index=render_index,
            )
            uniforms_used.append(uniforms)
            renderer.render(uniforms)
            after_count = collector_buffer.get_count()
            collected_this_frame = int(max(0, after_count - before_count))
            samples_per_frame.append(collected_this_frame)

            run.log(
                {
                    "dataset/collection/frame": int(render_index + 1),
                    "dataset/collection/render_index": int(render_index),
                    "dataset/collection/samples_collected_this_frame": collected_this_frame,
                    "dataset/collection/samples_collected_total": int(after_count),
                    "dataset/collection/uniforms": _to_json_safe(uniforms),
                }
            )

            render_index += 1
    finally:
        renderer.detach(attachment)

    collection_duration_s = float(time.time() - start)
    collected_count = collector_buffer.get_count()
    if collected_count < total_samples:
        raise RuntimeError(
            f"Collected only {collected_count}/{total_samples} requested samples"
        )

    pooled_samples = collector_buffer.get_data()[:total_samples].copy()
    rng = np.random.default_rng(config.random_seed)
    train_samples, validation_samples = _shuffle_and_split_samples(
        samples=pooled_samples,
        train_samples=config.train_samples,
        validation_samples=config.validation_samples,
        rng=rng,
    )

    train_buffer.copy_from_numpy(train_samples)
    validation_buffer.copy_from_numpy(validation_samples)

    train_min = np.min(train_samples, axis=0)
    train_mean = np.mean(train_samples, axis=0)
    train_max = np.max(train_samples, axis=0)
    validation_min = np.min(validation_samples, axis=0)
    validation_mean = np.mean(validation_samples, axis=0)
    validation_max = np.max(validation_samples, axis=0)

    summary_payload = {
        "dataset/collection/frames_rendered": int(render_index),
        "dataset/collection/total_duration_s": collection_duration_s,
        "dataset/collection/target_total_samples": total_samples,
        "dataset/collection/uniforms_used": _to_json_safe(uniforms_used),
        "dataset/collection/samples_per_frame": _to_json_safe(samples_per_frame),
        "dataset/train/num_samples": int(config.train_samples),
        "dataset/validation/num_samples": int(config.validation_samples),
        "dataset/train/sample_dim_min": _to_json_safe(train_min),
        "dataset/train/sample_dim_mean": _to_json_safe(train_mean),
        "dataset/train/sample_dim_max": _to_json_safe(train_max),
        "dataset/validation/sample_dim_min": _to_json_safe(validation_min),
        "dataset/validation/sample_dim_mean": _to_json_safe(validation_mean),
        "dataset/validation/sample_dim_max": _to_json_safe(validation_max),
    }
    run.log(summary_payload)
    for key, value in summary_payload.items():
        run.summary[key] = value

    if config.log_dataset_artifact:
        _log_dataset_artifact(
            run=run,
            artifact_name=config.dataset_artifact_name,
            train_samples=train_samples,
            validation_samples=validation_samples,
        )

    return CollectedDataset(
        train_buffer=train_buffer,
        validation_buffer=validation_buffer,
        train_sample_count=int(config.train_samples),
        validation_sample_count=int(config.validation_samples),
        collection_duration_s=collection_duration_s,
        frames_rendered=int(render_index),
        uniforms_used=uniforms_used,
        samples_per_frame=samples_per_frame,
    )
