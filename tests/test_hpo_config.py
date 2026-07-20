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


def test_parameter_spec_validate_value_accepts_in_domain() -> None:
    ParameterSpec.from_dict(
        {"name": "w", "type": "int", "choices": [16, 32]}
    ).validate_value(16, context="ctx")
    ParameterSpec.from_dict(
        {"name": "lr", "type": "float", "bounds": [1e-4, 1e-1]}
    ).validate_value(0.01, context="ctx")
    ParameterSpec.from_dict(
        {"name": "act", "type": "categorical", "choices": ["a", "b"]}
    ).validate_value("a", context="ctx")


def test_parameter_spec_validate_value_rejects_out_of_domain() -> None:
    with pytest.raises(PipelineError, match="not in choices"):
        ParameterSpec.from_dict(
            {"name": "w", "type": "int", "choices": [16, 32]}
        ).validate_value(128, context="ctx")
    with pytest.raises(PipelineError, match="out of bounds"):
        ParameterSpec.from_dict(
            {"name": "lr", "type": "float", "bounds": [1e-4, 1e-1]}
        ).validate_value(5.0, context="ctx")
    with pytest.raises(PipelineError, match="booleans are not valid"):
        ParameterSpec.from_dict(
            {"name": "n", "type": "int", "choices": [1, 2]}
        ).validate_value(True, context="ctx")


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


# ---------------------------------------------------------------------------
# Ax warm-start seeds
# ---------------------------------------------------------------------------


def _warm_start_params() -> list[dict]:
    return [
        {"name": "hidden_layers", "type": "int", "choices": [1, 2, 3]},
        {
            "name": "hidden_act",
            "type": "categorical",
            "choices": ["leaky_relu", "tanh"],
        },
        {"name": "learning_rate", "type": "float", "bounds": [1e-4, 1e-1]},
    ]


def _good_seed() -> dict:
    return {"hidden_layers": 1, "hidden_act": "leaky_relu", "learning_rate": 0.01}


def test_ax_warm_start_valid_seed_parses() -> None:
    cfg = parse_config(
        _cfg(
            optimizer="ax",
            parameters=_warm_start_params(),
            constraints={"speedup_min": 1.0},
            ax={"warm_start_trials": [_good_seed()]},
        )
    )
    assert cfg.hpo.ax["warm_start_trials"][0]["hidden_act"] == "leaky_relu"


def test_ax_warm_start_requires_complete_parameterization() -> None:
    seed = _good_seed()
    del seed["hidden_act"]
    with pytest.raises(PipelineError, match="complete parameterization"):
        parse_config(
            _cfg(
                optimizer="ax",
                parameters=_warm_start_params(),
                ax={"warm_start_trials": [seed]},
            )
        )


def test_ax_warm_start_rejects_out_of_domain_value() -> None:
    seed = _good_seed()
    seed["learning_rate"] = 5.0
    with pytest.raises(PipelineError, match="out of bounds"):
        parse_config(
            _cfg(
                optimizer="ax",
                parameters=_warm_start_params(),
                ax={"warm_start_trials": [seed]},
            )
        )


def test_ax_warm_start_requires_ax_optimizer() -> None:
    with pytest.raises(PipelineError, match="requires optimizer='ax'"):
        parse_config(
            _cfg(
                optimizer="wandb",
                parameters=_warm_start_params(),
                ax={"warm_start_trials": [_good_seed()]},
            )
        )


def test_ax_warm_start_requires_search_space() -> None:
    with pytest.raises(PipelineError, match="requires hpo.parameters"):
        parse_config(
            _cfg(
                optimizer="ax",
                parameters=[],
                ax={"warm_start_trials": [_good_seed()]},
            )
        )


# ---------------------------------------------------------------------------
# Ax generation-strategy knobs
# ---------------------------------------------------------------------------


def test_ax_initialization_budget_parses() -> None:
    cfg = parse_config(
        _cfg(
            optimizer="ax",
            ax={"initialization_budget": 12, "initialization_random_seed": 0},
        )
    )
    assert cfg.hpo.ax["initialization_budget"] == 12
    assert cfg.hpo.ax["initialization_random_seed"] == 0


@pytest.mark.parametrize(
    "ax, match",
    [
        ({"initialization_budget": 0}, "must be >= 1"),
        ({"initialization_budget": 1.5}, "must be an integer"),
        ({"initialization_budget": True}, "must be an integer"),
        ({"initialization_random_seed": -1}, "must be >= 0"),
        ({"initialization_random_seed": 1.5}, "must be an integer"),
    ],
)
def test_ax_generation_knobs_reject_bad_values(ax: dict, match: str) -> None:
    with pytest.raises(PipelineError, match=match):
        parse_config(_cfg(optimizer="ax", ax=ax))


def test_ax_initialization_budget_requires_ax_optimizer() -> None:
    with pytest.raises(PipelineError, match="requires optimizer='ax'"):
        parse_config(_cfg(optimizer="wandb", ax={"initialization_budget": 12}))


def test_ax_backend_initialization_budget_controls_node_sequence() -> None:
    """The configured budget drives N init trials (center + Sobol) before BO."""
    import tempfile
    import types
    from pathlib import Path

    from pipeline.hpo.ax_backend import AxBackend
    from pipeline.hpo.base import HpoSpec, TrialContext, TrialOutcome
    from pipeline.objectives import build_objective

    tmp = Path(tempfile.mkdtemp())
    paths = types.SimpleNamespace(
        run_id="run", sweep_id_file=tmp / "sweep_id.txt", sweep=tmp / "sweep"
    )
    ctx = TrialContext(
        pipeline_cfg=None,
        paths=paths,
        device=None,
        shader_config=None,
        canonical_shader_path=tmp,
        inference_shader_path=tmp,
        shader_dir=tmp,
        target_info=None,
        dataset_payload=None,
        evaluation_trajectory=None,
    )
    spec = HpoSpec(
        optimizer="ax",
        strategy="bayes",
        trials=5,
        parameters=[
            ParameterSpec("hidden_layers", "int", choices=[1, 2, 3]),
            ParameterSpec("learning_rate", "float", bounds=(1e-4, 1e-1), scaling="log"),
        ],
        objective_mode="single",
        objective=build_objective("neg_error", {"k": 50.0}),
        constraints=ConstraintsSpec(speedup_min=1.0),
        ax={"initialization_budget": 3, "initialization_random_seed": 0},
    )

    backend = AxBackend()
    backend.initialize(spec, ctx)
    nodes: list[str] = []
    while True:
        suggestion = backend.next_trial()
        if suggestion is None:
            break
        trial = backend._client._experiment.trials[suggestion.handle]
        nodes.append(trial.generator_runs[0]._generation_node_name)
        backend.report(
            TrialOutcome(
                trial_id=suggestion.trial_id,
                status="succeeded",
                metrics={"error": 0.2, "speedup": 0.9, "objective_score": -0.2},
            )
        )

    # budget=3 -> 1 center + 2 Sobol init trials, then BO (MBM) for the rest.
    assert nodes[:3] == ["CenterOfSearchSpace", "Sobol", "Sobol"]
    assert set(nodes[3:]) == {"MBM"}
    assert len(nodes) == 5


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
