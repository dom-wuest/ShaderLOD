"""HPO-config tests covering parameters, constraints, and cross-section rules.

No GPU required — pure config parsing.
"""

from __future__ import annotations

import pytest

from pipeline.config import parse_config
from pipeline.errors import PipelineError
from pipeline.hpo.constraints import (
    ConstraintsSpec,
    OutcomeConstraint,
    ParameterConstraint,
)
from pipeline.hpo.parameters import ParameterSpec


def _cfg(**hpo_overrides) -> dict:
    base_hpo: dict = {
        "optimizer": "wandb",
        "strategy": "bayes",
        "trials": 1,
        "parameters": [],
        "objective": {"mode": "single", "formula": {"name": "neg_error"}},
    }
    base_hpo.update(hpo_overrides)
    return {
        "shader_id": "demo",
        "target_function": "f",
        "model": {"type": "mlp"},
        "hpo": base_hpo,
    }


# ---------------------------------------------------------------------------
# ParameterSpec
# ---------------------------------------------------------------------------


def test_parameter_spec_int_choices_to_wandb_and_ax_range_when_contiguous() -> None:
    spec = ParameterSpec.from_dict(
        {"name": "hidden_layers", "type": "int", "choices": [1, 2, 3, 4]}
    )
    wandb = spec.to_wandb_dict()
    assert wandb == {"values": [1, 2, 3, 4]}
    ax = spec.to_ax_config()
    assert ax.__class__.__name__ == "RangeParameterConfig"
    assert tuple(ax.bounds) == (1, 4)


def test_parameter_spec_int_choices_to_ax_choice_when_non_contiguous() -> None:
    spec = ParameterSpec.from_dict(
        {"name": "hidden_width", "type": "int", "choices": [16, 32, 48, 64]}
    )
    ax = spec.to_ax_config()
    assert ax.__class__.__name__ == "ChoiceParameterConfig"


def test_parameter_spec_float_bounds_log_scaling() -> None:
    spec = ParameterSpec.from_dict(
        {"name": "lr", "type": "float", "bounds": [1e-4, 1e-2], "scaling": "log"}
    )
    wandb = spec.to_wandb_dict()
    assert wandb["distribution"] == "log_uniform_values"
    ax = spec.to_ax_config()
    assert ax.__class__.__name__ == "RangeParameterConfig"


def test_parameter_spec_categorical_to_choice() -> None:
    spec = ParameterSpec.from_dict(
        {
            "name": "loss",
            "type": "categorical",
            "choices": ["L1", "L2", "L2Relative", "MAPE"],
            "ordered": False,
        }
    )
    ax = spec.to_ax_config()
    assert ax.__class__.__name__ == "ChoiceParameterConfig"
    wandb = spec.to_wandb_dict()
    assert wandb == {"values": ["L1", "L2", "L2Relative", "MAPE"]}


def test_parameter_spec_rejects_bounds_and_choices_together() -> None:
    with pytest.raises(PipelineError, match="exactly one"):
        ParameterSpec.from_dict(
            {"name": "x", "type": "int", "bounds": [1, 4], "choices": [1, 2, 3]}
        )


def test_parameter_spec_log_scaling_requires_positive_bounds() -> None:
    with pytest.raises(PipelineError, match="positive bounds"):
        ParameterSpec.from_dict(
            {"name": "x", "type": "float", "bounds": [0.0, 1.0], "scaling": "log"}
        )


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def test_outcome_constraint_parse_speedup_geq() -> None:
    c = OutcomeConstraint.parse("speedup >= 1.0")
    assert c.metric == "speedup" and c.op == ">=" and c.rhs == 1.0


def test_outcome_constraint_rejects_unknown_metric() -> None:
    with pytest.raises(PipelineError, match="unknown metric"):
        OutcomeConstraint.parse("magic >= 1.0")


def test_outcome_constraint_rejects_malformed_string() -> None:
    with pytest.raises(PipelineError, match="not of the form"):
        OutcomeConstraint.parse("speedup is big")


def test_parameter_constraint_accepts_linear_sum() -> None:
    c = ParameterConstraint.parse("a + b <= 100", {"a", "b"})
    assert c.referenced_names == ["a", "b"]


def test_parameter_constraint_rejects_nonlinear() -> None:
    with pytest.raises(PipelineError, match="not linear"):
        ParameterConstraint.parse("a * b <= 100", {"a", "b"})


def test_parameter_constraint_rejects_unknown_identifier() -> None:
    with pytest.raises(PipelineError, match="unknown identifier"):
        ParameterConstraint.parse("a + z <= 100", {"a", "b"})


# ---------------------------------------------------------------------------
# Cross-section validation
# ---------------------------------------------------------------------------


def test_wandb_rejects_multi_objective() -> None:
    with pytest.raises(PipelineError, match="optimizer='ax'"):
        parse_config(_cfg(optimizer="wandb", objective={"mode": "multi"}))


def test_wandb_rejects_outcome_constraints() -> None:
    with pytest.raises(PipelineError, match="optimizer='ax'"):
        parse_config(
            _cfg(
                optimizer="wandb",
                constraints={"outcome": ["speedup >= 1.0"]},
            )
        )


def test_ax_rejects_grid_strategy() -> None:
    with pytest.raises(PipelineError, match="optimizer='wandb'"):
        parse_config(_cfg(optimizer="ax", strategy="grid"))


def test_ax_multi_objective_with_constraints_parses() -> None:
    cfg = parse_config(
        _cfg(
            optimizer="ax",
            objective={"mode": "multi"},
            constraints={"outcome": ["speedup >= 1.0"]},
        )
    )
    assert cfg.hpo.optimizer == "ax"
    assert cfg.hpo.objective.mode == "multi"
    assert not cfg.hpo.constraints.empty


def test_ax_multi_rejects_formula() -> None:
    with pytest.raises(PipelineError, match="does not take a formula"):
        parse_config(
            _cfg(
                optimizer="ax",
                objective={
                    "mode": "multi",
                    "formula": {"name": "neg_error"},
                },
            )
        )


def test_parameter_name_uniqueness_enforced() -> None:
    with pytest.raises(PipelineError, match="duplicate name"):
        parse_config(
            _cfg(
                parameters=[
                    {"name": "x", "type": "int", "choices": [1, 2]},
                    {"name": "x", "type": "int", "choices": [3, 4]},
                ]
            )
        )


def test_constraints_spec_from_dict_with_parameter_constraint() -> None:
    spec = ConstraintsSpec.from_dict(
        {"parameter": ["a + b <= 100"]}, parameter_names={"a", "b"}
    )
    assert not spec.empty
    assert spec.parameter[0].raw == "a + b <= 100"
