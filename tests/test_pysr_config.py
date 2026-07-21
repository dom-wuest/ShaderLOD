"""Tests for model.pysr config parsing + validation. No GPU."""

from __future__ import annotations

import pytest

from pipeline.config import (
    PySRDefaults,
    _build_pysr_defaults,
    _to_serialisable,
    parse_config,
)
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
    assert p.operator_costs == {}
    assert p.extra_options == {"warm_start": True}


# --- per-operator costs ----------------------------------------------------


def test_operator_costs_parsed_from_annotated_entries() -> None:
    p = _build_pysr_defaults(
        {
            "binary_operators": ["+", {"op": "pow", "cost": 5}],
            "unary_operators": ["abs", {"op": "sin", "cost": 3}, {"op": "exp"}],
        }
    )
    # Names are normalised to bare strings; only explicit costs are recorded.
    assert p.binary_operators == ["+", "pow"]
    assert p.unary_operators == ["abs", "sin", "exp"]
    assert p.operator_costs == {"pow": 5, "sin": 3}


def test_operator_costs_merge_across_lists() -> None:
    p = _build_pysr_defaults(
        {
            "binary_operators": [{"op": "max", "cost": 2}],
            "unary_operators": [{"op": "sin", "cost": 3}],
        }
    )
    assert p.operator_costs == {"max": 2, "sin": 3}


def test_operator_costs_survive_resolved_config_round_trip() -> None:
    cfg = parse_config(
        _cfg(
            {
                "binary_operators": ["+", {"op": "pow", "cost": 5}],
                "unary_operators": [{"op": "sin", "cost": 3}, "cos"],
            }
        )
    )
    dumped = _to_serialisable(cfg)
    assert dumped["model"]["pysr"]["binary_operators"] == [
        "+",
        {"op": "pow", "cost": 5},
    ]
    assert "operator_costs" not in dumped["model"]["pysr"]

    reparsed = parse_config({**dumped, "shader_id": cfg.shader_id})
    assert reparsed.model.pysr.operator_costs == cfg.model.pysr.operator_costs
    assert reparsed.model.pysr.unary_operators == cfg.model.pysr.unary_operators


@pytest.mark.parametrize(
    "bad",
    [
        {"unary_operators": [{"cost": 3}]},  # no 'op'
        {"unary_operators": [{"op": "", "cost": 3}]},  # empty 'op'
        {"unary_operators": [{"op": "sin", "complexity": 3}]},  # unknown key
        {"unary_operators": [{"op": "sin", "cost": 0}]},  # cost < 1
        {"unary_operators": [{"op": "sin", "cost": 1.5}]},  # non-int cost
        {"unary_operators": [{"op": "sin", "cost": True}]},  # bool cost
        {"unary_operators": ["sin", {"op": "sin", "cost": 2}]},  # duplicate op
        {  # same op in both lists with conflicting costs
            "binary_operators": [{"op": "min", "cost": 2}],
            "unary_operators": [{"op": "min", "cost": 4}],
        },
        {"complexity_of_operators": {"sin": 3}},  # removed key
    ],
)
def test_invalid_operator_costs_rejected(bad: dict) -> None:
    with pytest.raises(PipelineError):
        _build_pysr_defaults(bad)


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
        {"extra_options": [1]},
    ],
)
def test_invalid_pysr_fields_rejected(bad: dict) -> None:
    with pytest.raises(PipelineError):
        _build_pysr_defaults(bad)
