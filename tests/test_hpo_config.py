"""HPO-config tests covering parameters, constraints, and cross-section rules.

No GPU required — pure config parsing.
"""

from __future__ import annotations

import pytest

from pipeline.config import parse_config
from pipeline.errors import PipelineError
from pipeline.hpo.constraints import ConstraintsSpec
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


def test_constraints_outcome_ax_strings_and_metrics() -> None:
    spec = ConstraintsSpec.from_dict(
        {"speedup_min": 1.0, "error_max": 0.01}, objective_mode="multi"
    )
    assert spec.outcome_ax_strings() == ["speedup >= 1.0", "error <= 0.01"]
    assert spec.constrained_metrics == {"speedup", "error"}
    assert not spec.empty


def test_constraints_score_min_metric_is_objective_score() -> None:
    spec = ConstraintsSpec.from_dict({"score_min": 0.5}, objective_mode="single")
    assert spec.outcome_ax_strings() == ["objective_score >= 0.5"]
    assert spec.constrained_metrics == {"objective_score"}


def test_constraints_empty_by_default() -> None:
    assert ConstraintsSpec.from_dict(None, objective_mode="single").empty
    assert ConstraintsSpec.from_dict({}, objective_mode="multi").empty


def test_constraints_reject_unknown_key() -> None:
    with pytest.raises(PipelineError, match="unknown key"):
        ConstraintsSpec.from_dict({"magic_min": 1.0}, objective_mode="single")


def test_constraints_reject_non_numeric() -> None:
    with pytest.raises(PipelineError, match="must be a number"):
        ConstraintsSpec.from_dict({"speedup_min": "big"}, objective_mode="single")


def test_constraints_score_min_rejected_in_multi() -> None:
    with pytest.raises(PipelineError, match="single-objective"):
        ConstraintsSpec.from_dict({"score_min": 0.5}, objective_mode="multi")


def test_constraints_feasibility_and_violations() -> None:
    spec = ConstraintsSpec(speedup_min=1.0, error_max=0.01)
    assert spec.is_feasible({"speedup": 1.2, "error": 0.005})
    assert not spec.is_feasible({"speedup": 0.9, "error": 0.005})
    assert spec.violations({"speedup": 0.9, "error": 0.02}) == [
        "speedup >= 1.0",
        "error <= 0.01",
    ]
    # Missing metric counts as a violation.
    assert spec.violations({}) == ["speedup >= 1.0", "error <= 0.01"]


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
                constraints={"speedup_min": 1.0},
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
            constraints={"speedup_min": 1.0},
        )
    )
    assert cfg.hpo.optimizer == "ax"
    assert cfg.hpo.objective.mode == "multi"
    assert not cfg.hpo.constraints.empty
    assert cfg.hpo.constraints.speedup_min == 1.0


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


def test_ax_single_objective_with_score_and_outcome_constraints_parses() -> None:
    cfg = parse_config(
        _cfg(
            optimizer="ax",
            objective={"mode": "single", "formula": {"name": "neg_error"}},
            constraints={"score_min": 0.5, "speedup_min": 1.0},
        )
    )
    assert cfg.hpo.constraints.score_min == 0.5
    assert cfg.hpo.constraints.speedup_min == 1.0
    # speedup must be reported to Ax so it can model the extra constraint.
    assert cfg.hpo.constraints.constrained_metrics == {"objective_score", "speedup"}
