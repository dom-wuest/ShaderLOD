from __future__ import annotations

import numpy as np
import pytest

from training_loop.batch_provider import _build_wrapped_epoch_indices
from training_loop.dataset import (
    DatasetCollectionConfig,
    _shuffle_and_split_samples,
    _validate_config,
)


def test_build_wrapped_epoch_indices_no_shuffle_wraps_in_order() -> None:
    rng = np.random.default_rng(123)
    result = _build_wrapped_epoch_indices(
        rng=rng,
        sample_count=5,
        required_count=12,
        shuffle=False,
    )
    expected = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1], dtype=np.uint32)
    np.testing.assert_array_equal(result, expected)


def test_build_wrapped_epoch_indices_shuffle_is_deterministic_for_seed() -> None:
    rng_a = np.random.default_rng(17)
    rng_b = np.random.default_rng(17)

    a = _build_wrapped_epoch_indices(
        rng=rng_a,
        sample_count=9,
        required_count=20,
        shuffle=True,
    )
    b = _build_wrapped_epoch_indices(
        rng=rng_b,
        sample_count=9,
        required_count=20,
        shuffle=True,
    )
    np.testing.assert_array_equal(a, b)


def test_shuffle_and_split_samples_is_deterministic() -> None:
    samples = np.arange(60, dtype=np.float32).reshape(12, 5)

    train_a, val_a = _shuffle_and_split_samples(
        samples=samples,
        train_samples=8,
        validation_samples=4,
        rng=np.random.default_rng(42),
    )
    train_b, val_b = _shuffle_and_split_samples(
        samples=samples,
        train_samples=8,
        validation_samples=4,
        rng=np.random.default_rng(42),
    )

    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(val_a, val_b)


def test_shuffle_and_split_samples_raises_when_input_too_small() -> None:
    samples = np.arange(30, dtype=np.float32).reshape(6, 5)
    with pytest.raises(ValueError, match="expected at least"):
        _shuffle_and_split_samples(
            samples=samples,
            train_samples=5,
            validation_samples=3,
            rng=np.random.default_rng(1),
        )


def test_dataset_collection_config_validation_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="sample_shape"):
        _validate_config(
            DatasetCollectionConfig(
                sample_shape=(),
                train_samples=8,
                validation_samples=2,
            )
        )
