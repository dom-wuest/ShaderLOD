from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline.config import parse_config  # type: ignore[import-not-found]
from pipeline.errors import PipelineError  # type: ignore[import-not-found]
from pipeline.experiments import (  # type: ignore[import-not-found]
    deep_merge,
    resolve_all,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_deep_merge_replaces_lists_and_recurses_into_dicts() -> None:
    parent = {
        "shader_id": "X",
        "model": {"mlp": {"hidden_width": 32, "loss": "L2Relative"}},
        "logging": {"wandb": {"project": "p", "tags": ["a", "b"]}},
    }
    child = {
        "name": "run-1",
        "model": {"mlp": {"hidden_width": 64}},
    }

    merged = deep_merge(parent, child)

    # Child overrides
    assert merged["name"] == "run-1"
    assert merged["model"]["mlp"]["hidden_width"] == 64
    # Parent fields preserved through deep-merge
    assert merged["model"]["mlp"]["loss"] == "L2Relative"
    assert merged["logging"]["wandb"]["tags"] == ["a", "b"]
    # Inputs untouched
    assert parent["model"]["mlp"]["hidden_width"] == 32


def test_resolve_all_classifies_files_and_merges(tmp_path: Path) -> None:
    folder = tmp_path / "suite"
    parent_hpo = {
        "optimizer": "wandb",
        "strategy": "bayes",
        "trials": 1,
        "parameters": [],
        "objective": {"mode": "single", "formula": {"name": "neg_error"}},
    }
    _write(
        folder / "shuffle.experiment.json",
        {
            "name": "Shuffle ablation",
            "description": "Compare shuffle on vs off.",
            "shader_id": "7fBSWy",
            "target_function": "mainImage",
            "model": {"type": "mlp"},
            "hpo": parent_hpo,
            "logging": {"wandb": {"tags": ["shuffle"]}},
        },
    )
    _write(
        folder / "shuffle" / "on.json",
        {
            "experiment": "shuffle",
            "name": "shuffle on",
            "model": {"mlp": {"shuffle_training_samples": True}},
        },
    )
    _write(
        folder / "shuffle" / "off.json",
        {
            "experiment": "shuffle",
            "name": "shuffle off",
            "model": {"mlp": {"shuffle_training_samples": False}},
        },
    )
    _write(
        folder / "standalone.json",
        {
            "shader_id": "Xds3zN",
            "target_function": "mainImage",
            "model": {"type": "mlp"},
            "hpo": parent_hpo,
        },
    )

    experiments, runs = resolve_all(folder)

    assert list(experiments.keys()) == ["shuffle"]
    assert experiments["shuffle"].name == "Shuffle ablation"
    assert experiments["shuffle"].description == "Compare shuffle on vs off."

    # Three runs (two children + standalone), discovered deterministically.
    by_name = {r.source_path.name: r for r in runs}
    assert set(by_name) == {"on.json", "off.json", "standalone.json"}

    # Child runs carry the experiment back-pointer and inherit parent fields.
    on_cfg = parse_config(by_name["on.json"].merged, source="on.json")
    assert on_cfg.experiment == "shuffle"
    assert on_cfg.name == "shuffle on"
    assert on_cfg.shader_id == "7fBSWy"
    assert on_cfg.model.mlp.shuffle_training_samples is True
    # Parent tags survive (child didn't replace them).
    assert on_cfg.logging.wandb.tags == ["shuffle"]

    off_cfg = parse_config(by_name["off.json"].merged, source="off.json")
    assert off_cfg.model.mlp.shuffle_training_samples is False

    # Standalone keeps its own shader_id and has no experiment.
    standalone_cfg = parse_config(
        by_name["standalone.json"].merged, source="standalone.json"
    )
    assert standalone_cfg.experiment is None
    assert standalone_cfg.name is None
    assert standalone_cfg.shader_id == "Xds3zN"


def test_resolve_all_errors_on_unknown_experiment_reference(tmp_path: Path) -> None:
    folder = tmp_path / "suite"
    _write(
        folder / "child.json",
        {"experiment": "nope", "shader_id": "X", "target_function": "f"},
    )

    with pytest.raises(PipelineError, match="unknown experiment 'nope'"):
        resolve_all(folder)


def test_resolve_all_errors_on_duplicate_experiment_keys(tmp_path: Path) -> None:
    folder = tmp_path / "suite"
    _write(folder / "a" / "x.experiment.json", {"shader_id": "X"})
    _write(folder / "b" / "x.experiment.json", {"shader_id": "Y"})

    with pytest.raises(PipelineError, match="Duplicate experiment key 'x'"):
        resolve_all(folder)
