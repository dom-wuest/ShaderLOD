"""Tests for model.pysr config parsing + validation. No GPU."""

from __future__ import annotations

import pytest

from pipeline.config import PySRDefaults, _build_pysr_defaults, parse_config
from pipeline.errors import PipelineError


def _cfg(pysr: dict) -> dict:
    return {
        "shader_id": "demo",
        "target_function": "f",
        "model": {"type": "pysr", "pysr": pysr},
        "dataset": {"train_samples": 10, "validation_samples": 2},
        "hpo": {
            "optimizer": "wandb",
            "strategy": "bayes",
            "trials": 1,
            "objective": {"mode": "single", "formula": {"name": "neg_error"}},
        },
    }


def test_defaults_match_pysr_stock_and_gpu_operators() -> None:
    d = PySRDefaults()
    assert d.niterations == 100
    assert d.binary_operators == ["+", "-", "*", "/", "min", "max", "pow", "mod"]
    assert d.unary_operators == [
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
    assert d.multi_output_strategy == "rank_align"
    assert d.fit_subsample == 10_000


def test_parse_full_pysr_block() -> None:
    cfg = parse_config(
        _cfg(
            {
                "niterations": 20,
                "maxsize": 18,
                "unary_operators": ["sin", "cos"],
                "binary_operators": ["+", "*"],
                "multi_output_strategy": "best",
                "max_candidates": 5,
                "fit_subsample": None,
                "complexity_of_operators": {"sin": 3, "cos": 3},
                "extra_options": {"warm_start": True},
            }
        )
    )
    p = cfg.model.pysr
    assert p.niterations == 20
    assert p.maxsize == 18
    assert p.unary_operators == ["sin", "cos"]
    assert p.multi_output_strategy == "best"
    assert p.max_candidates == 5
    assert p.fit_subsample is None
    assert p.complexity_of_operators == {"sin": 3, "cos": 3}
    assert p.extra_options == {"warm_start": True}


def test_missing_pysr_block_uses_defaults() -> None:
    cfg = parse_config(
        {
            "shader_id": "demo",
            "target_function": "f",
            "model": {"type": "pysr"},
            "dataset": {"train_samples": 10, "validation_samples": 2},
            "hpo": {
                "optimizer": "wandb",
                "strategy": "bayes",
                "trials": 1,
                "objective": {"mode": "single", "formula": {"name": "neg_error"}},
            },
        }
    )
    assert cfg.model.pysr.niterations == 100


@pytest.mark.parametrize(
    "bad",
    [
        {"multi_output_strategy": "nope"},
        {"unary_operators": []},
        {"unary_operators": [1, 2]},
        {"binary_operators": "nope"},
        {"complexity_of_operators": [1, 2]},
        {"extra_options": [1]},
    ],
)
def test_invalid_pysr_fields_rejected(bad: dict) -> None:
    with pytest.raises(PipelineError):
        _build_pysr_defaults(bad)
