"""Tests for the pipeline's metric/objective configuration glue (new schema).

Covers:
- FLIP metric strings parse through EvaluationConfig.
- PSNR-based objectives reject non-MSE metrics at config time.
- Legacy `mse_mean` / `neg_mse` aliases still resolve (read-only back-compat).
- Generic `error_*` fields on EvaluationResult.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from common.FramebufferUtils import save_scalar_exr
from pipeline.config import (
    VALID_METRIC_NAMES,
    parse_config,
)
from pipeline.errors import PipelineError
from pipeline.objectives import build_objective
from training_loop.evaluation import EvaluationResult


def _base_config(**overrides) -> dict:
    cfg: dict = {
        "shader_id": "demo",
        "target_function": "f",
        "model": {"type": "mlp"},
        "hpo": {
            "optimizer": "wandb",
            "strategy": "bayes",
            "trials": 1,
            "parameters": [],
            "objective": {
                "mode": "single",
                "formula": {"name": "neg_error"},
            },
        },
    }
    # Shallow-merge: overrides at top level replace; "hpo" overrides merge one level deep.
    for k, v in overrides.items():
        if k == "hpo" and isinstance(v, dict):
            cfg["hpo"].update(v)
        else:
            cfg[k] = v
    return cfg


def test_flip_metric_names_are_valid() -> None:
    assert "flip_gpu" in VALID_METRIC_NAMES
    assert "flip_cpu" in VALID_METRIC_NAMES
    assert "mse_gpu" in VALID_METRIC_NAMES
    assert "mse_cpu" in VALID_METRIC_NAMES


def test_rmse_mrse_metric_names_are_valid() -> None:
    for name in ("rmse_gpu", "rmse_cpu", "mrse_gpu", "mrse_cpu"):
        assert name in VALID_METRIC_NAMES


def test_parse_config_accepts_flip_metric() -> None:
    cfg = parse_config(_base_config(evaluation={"metric": "flip_gpu"}))
    assert cfg.evaluation.metric == "flip_gpu"


@pytest.mark.parametrize("metric", ["rmse_gpu", "rmse_cpu", "mrse_gpu", "mrse_cpu"])
def test_parse_config_accepts_rmse_mrse_metric(metric: str) -> None:
    cfg = parse_config(_base_config(evaluation={"metric": metric}))
    assert cfg.evaluation.metric == metric


@pytest.mark.parametrize("metric", ["rmse_gpu", "mrse_gpu"])
def test_psnr_objective_rejects_rmse_mrse_metric(metric: str) -> None:
    # PSNR's 10*log10(1/error) assumes error == MSE; rmse/mrse do not start with
    # "mse", so the PSNR objective must reject them at config time.
    with pytest.raises(PipelineError, match="log_speedup_psnr"):
        parse_config(
            _base_config(
                evaluation={"metric": metric},
                hpo={
                    "objective": {
                        "mode": "single",
                        "formula": {"name": "log_speedup_psnr"},
                    }
                },
            )
        )


def test_parse_config_rejects_unknown_metric() -> None:
    with pytest.raises(PipelineError, match="Unknown evaluation.metric"):
        parse_config(_base_config(evaluation={"metric": "ssim_gpu"}))


def test_psnr_objective_rejects_flip_metric() -> None:
    with pytest.raises(PipelineError, match="log_speedup_psnr"):
        parse_config(
            _base_config(
                evaluation={"metric": "flip_gpu"},
                hpo={
                    "objective": {
                        "mode": "single",
                        "formula": {"name": "log_speedup_psnr"},
                    }
                },
            )
        )


def test_psnr_objective_accepts_mse_metric() -> None:
    cfg = parse_config(
        _base_config(
            evaluation={"metric": "mse_gpu"},
            hpo={
                "objective": {
                    "mode": "single",
                    "formula": {"name": "log_speedup_psnr"},
                }
            },
        )
    )
    assert cfg.hpo.objective.formula_name == "log_speedup_psnr"


def test_legacy_objective_aliases_resolve() -> None:
    """Old objective names (`neg_mse`, `mse_mean`) keep working in configs."""
    cfg = parse_config(
        _base_config(
            hpo={"objective": {"mode": "single", "formula": {"name": "neg_mse"}}}
        )
    )
    assert cfg.hpo.objective.formula_name == "neg_mse"
    obj = build_objective(cfg.hpo.objective.formula_name)
    assert obj.name == "neg_error"
    assert obj.evaluate(0.5, 2.0) == pytest.approx(-0.5)


def test_evaluation_result_uses_error_fields() -> None:
    field_names = {f.name for f in fields(EvaluationResult)}
    assert "error_mean" in field_names
    assert "error_std" in field_names
    assert "error_min" in field_names
    assert "error_max" in field_names
    assert "mse_mean" not in field_names
    assert "mse_std" not in field_names


def test_save_scalar_exr_roundtrip(tmp_path) -> None:
    """save_scalar_exr writes a readable 1-channel float32 EXR."""
    import slangpy as spy

    src = np.linspace(0.0, 1.0, 64 * 48, dtype=np.float32).reshape(48, 64)
    out_path = tmp_path / "scalar.exr"
    save_scalar_exr(src, out_path)

    assert out_path.is_file()
    bitmap = spy.Bitmap(str(out_path))
    loaded = np.asarray(bitmap)
    if loaded.ndim == 3 and loaded.shape[-1] == 1:
        loaded = loaded[..., 0]
    assert loaded.shape == src.shape
    np.testing.assert_allclose(loaded, src, rtol=0.0, atol=1e-5)
