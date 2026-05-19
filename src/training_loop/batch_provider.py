from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import slangpy as spy

from training_buffer.TrainingSampleBuffer import TrainingSampleBuffer


def _build_wrapped_epoch_indices(
    *,
    rng: np.random.Generator,
    sample_count: int,
    required_count: int,
    shuffle: bool,
) -> np.ndarray:
    """Build one epoch of training indices with wrap-around support."""
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0")
    if required_count <= 0:
        raise ValueError("required_count must be > 0")

    indices = np.empty((required_count,), dtype=np.uint32)
    filled = 0

    while filled < required_count:
        if shuffle:
            chunk = rng.permutation(sample_count).astype(np.uint32, copy=False)
        else:
            chunk = np.arange(sample_count, dtype=np.uint32)

        take = min(sample_count, required_count - filled)
        indices[filled : filled + take] = chunk[:take]
        filled += take

    return indices


class DatasetBatchProvider(Protocol):
    """Abstract provider for training/evaluation datasets and batch indices."""

    @property
    def training_sample_count(self) -> int:
        raise NotImplementedError

    @property
    def validation_sample_count(self) -> int:
        raise NotImplementedError

    def begin_epoch(
        self,
        *,
        epoch: int,
        shuffle: bool,
        rng: np.random.Generator,
        batch_size: int,
    ) -> None:
        raise NotImplementedError

    def get_training_batch(
        self,
        *,
        batch_index: int,
        batch_size: int,
    ) -> tuple[TrainingSampleBuffer, spy.NDBuffer, int, int]:
        """Return (dataset, epoch_index_buffer, batch_offset, batch_count).

        The epoch_index_buffer holds all shuffled indices for the epoch; batch_offset
        is the start of this batch's slice within that buffer.
        """
        raise NotImplementedError

    def get_training_eval_dataset(self) -> tuple[TrainingSampleBuffer, int]:
        raise NotImplementedError

    def get_validation_eval_dataset(self) -> tuple[TrainingSampleBuffer, int]:
        raise NotImplementedError


@dataclass
class InMemoryDatasetBatchProvider:
    """In-memory dataset provider for fixed GPU-resident datasets.

    The provider keeps training/validation buffers resident and updates one reusable
    GPU index buffer per training step.
    """

    device: spy.Device
    training_buffer: TrainingSampleBuffer
    validation_buffer: TrainingSampleBuffer

    def __post_init__(self) -> None:
        self._training_sample_count = int(self.training_buffer.num_elems)
        self._validation_sample_count = int(self.validation_buffer.num_elems)
        if self._training_sample_count <= 0:
            raise ValueError("training_buffer must contain at least one sample")
        if self._validation_sample_count <= 0:
            raise ValueError("validation_buffer must contain at least one sample")

        self._epoch_batch_size: int | None = None
        self._num_batches_per_epoch: int = 0
        self._epoch_index_buffer: spy.NDBuffer | None = None

    @property
    def training_sample_count(self) -> int:
        return self._training_sample_count

    @property
    def validation_sample_count(self) -> int:
        return self._validation_sample_count

    def begin_epoch(
        self,
        *,
        epoch: int,
        shuffle: bool,
        rng: np.random.Generator,
        batch_size: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        del epoch  # reserved for future providers

        self._num_batches_per_epoch = math.ceil(
            self._training_sample_count / batch_size
        )
        required_count = self._num_batches_per_epoch * batch_size
        epoch_indices = _build_wrapped_epoch_indices(
            rng=rng,
            sample_count=self._training_sample_count,
            required_count=required_count,
            shuffle=shuffle,
        )

        if self._epoch_index_buffer is None or self._epoch_batch_size != batch_size:
            self._epoch_index_buffer = spy.NDBuffer(
                self.device,
                "uint",
                shape=(required_count,),
            )
        self._epoch_index_buffer.copy_from_numpy(epoch_indices)
        self._epoch_batch_size = batch_size

    def get_training_batch(
        self,
        *,
        batch_index: int,
        batch_size: int,
    ) -> tuple[TrainingSampleBuffer, spy.NDBuffer, int, int]:
        if self._epoch_index_buffer is None:
            raise RuntimeError(
                "begin_epoch(...) must be called before get_training_batch(...)"
            )
        if self._epoch_batch_size != batch_size:
            raise ValueError(
                "batch_size does not match begin_epoch configuration: "
                f"expected {self._epoch_batch_size}, got {batch_size}"
            )
        if batch_index < 0 or batch_index >= self._num_batches_per_epoch:
            raise IndexError(
                f"batch_index out of range: {batch_index} not in [0, {self._num_batches_per_epoch})"
            )

        batch_offset = batch_index * batch_size
        return self.training_buffer, self._epoch_index_buffer, batch_offset, batch_size

    def get_training_eval_dataset(self) -> tuple[TrainingSampleBuffer, int]:
        return self.training_buffer, self._training_sample_count

    def get_validation_eval_dataset(self) -> tuple[TrainingSampleBuffer, int]:
        return self.validation_buffer, self._validation_sample_count
