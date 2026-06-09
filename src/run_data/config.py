"""Config / summary parsing helpers (schema-aware, framework-free)."""

from __future__ import annotations

from typing import Any


def extract_objective_dict(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``{name, k}`` from a config dict, supporting both schemas.

    New schema reads ``hpo.objective.formula``; legacy schema reads
    ``optimization.objective``. Multi-objective configs return None
    (no single-objective formula to score against).
    """
    hpo = config.get("hpo")
    if isinstance(hpo, dict):
        obj = hpo.get("objective") or {}
        if isinstance(obj, dict):
            if obj.get("mode") == "multi":
                return None
            formula = obj.get("formula") or {}
            if isinstance(formula, dict) and formula:
                return {
                    "name": str(formula.get("name") or "neg_error"),
                    "k": float(formula.get("k") or 50.0),
                }
    legacy = (config.get("optimization") or {}).get("objective") or {}
    if isinstance(legacy, dict) and legacy:
        return {
            "name": str(legacy.get("name") or "neg_error"),
            "k": float(legacy.get("k") or 50.0),
        }
    if isinstance(legacy, str) and legacy:
        return {"name": legacy, "k": 50.0}
    return None


def extract_model_section(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return ``(backend, defaults_dict)`` for the model section.

    Supports both new (``model.type``/``model.mlp``/``model.lut``) and
    legacy (``optimization.backend``/``optimization.model_defaults``/
    ``optimization.lut_defaults``) schemas.
    """
    model_section = config.get("model") or {}
    optimization = config.get("optimization") or {}
    backend = (model_section.get("type") or optimization.get("backend") or "").lower()
    if backend == "lut":
        defaults = model_section.get("lut") or optimization.get("lut_defaults") or {}
    elif backend == "mlp":
        defaults = model_section.get("mlp") or optimization.get("model_defaults") or {}
    else:
        defaults = {}
    return backend, defaults


def pick_error_value(d: dict[str, Any], suffix: str) -> Any:
    """Read `error_<suffix>` with a fallback to legacy `mse_<suffix>` key.

    Old summary.json / eval_report.json files written before the generic-error
    rename use mse_* keys. New writes use error_*. This shim keeps both readable.
    """
    val = d.get(f"error_{suffix}")
    if val is None:
        val = d.get(f"mse_{suffix}")
    return val


def pick_trial_metric(ts: dict[str, Any], key: str) -> Any:
    """Read a trial metric from the new `metrics` sub-dict, fall back to legacy flat keys.

    The HPO refactor moved per-trial metrics under
    ``sweep.trials[i].metrics.{error,speedup,objective_score,...}``. Older runs
    stored them at the trial top level as ``error_mean`` / ``mse_mean`` /
    ``speedup_ratio_mean`` / ``objective_score``.
    """
    metrics = ts.get("metrics") or {}
    if key in metrics:
        return metrics[key]
    if key == "error":
        return (
            ts.get("error_mean")
            if ts.get("error_mean") is not None
            else ts.get("mse_mean")
        )
    if key == "speedup":
        return ts.get("speedup_ratio_mean")
    return ts.get(key)


def read_constraints(
    hpo_cfg: Any,
) -> tuple[float | None, float | None, float | None]:
    """Read the flat outcome constraints (speedup_min, error_max, score_min).

    Defensive: reads the three optional floats directly so legacy/odd configs
    can't raise. Returns (None, None, None) when no constraints are set.
    """
    if not isinstance(hpo_cfg, dict):
        return None, None, None
    cons = hpo_cfg.get("constraints") or {}
    if not isinstance(cons, dict):
        return None, None, None

    def _f(key: str) -> float | None:
        v = cons.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v)

    return _f("speedup_min"), _f("error_max"), _f("score_min")


def resolve_run_status(summary: dict[str, Any]) -> str:
    """Run-level status with backward compatibility.

    Prefers the new top-level ``status`` ("succeeded" | "constraint_violated" |
    "error"); falls back to the legacy error-field derivation for summaries
    written before run-level status existed.
    """
    status = summary.get("status")
    if isinstance(status, str) and status:
        return status
    return "error" if summary.get("error") else "succeeded"
