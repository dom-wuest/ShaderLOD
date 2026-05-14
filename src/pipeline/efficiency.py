"""Efficiency score computation for sweep objectives."""

from __future__ import annotations

import math

_EPS = 1e-10


def compute_efficiency_score(
    mse_mean: float,
    speedup_ratio: float,
    objective_name: str,
    k: float = 50.0,
) -> float:
    """Compute a scalar efficiency score from MSE and speedup.

    All log-based formulas use log10, consistent with PSNR convention.
    Returns a value to *maximise* for every objective except ``mse_mean``
    (which is minimised directly via the normal sweep metric).
    """
    s = speedup_ratio
    e = max(mse_mean, _EPS)

    if objective_name == "mse_mean":
        return mse_mean
    if objective_name == "speedup_over_error":
        return s / e
    if objective_name == "speedup_log_error":
        return s * (-math.log10(e))
    if objective_name == "log_speedup_scaled":
        return math.log10(max(s, _EPS)) / (1.0 + k * e)
    if objective_name == "log_speedup_psnr":
        psnr = 10.0 * math.log10(1.0 / e)
        return math.log10(max(s, _EPS)) * psnr
    if objective_name == "clamped_speedup_log_error":
        return max(s - 1.0, 0.0) * (-math.log10(e))
    if objective_name == "speedup_minus1_log_error":
        return (s - 1.0) * (-math.log10(e))
    raise ValueError(f"Unknown objective name: {objective_name!r}")


def sweep_metric_for_objective(objective_name: str) -> dict[str, str]:
    """Return the W&B sweep metric dict for the given objective name."""
    if objective_name == "mse_mean":
        return {"goal": "minimize", "name": "eval/mse_mean"}
    return {"goal": "maximize", "name": f"eval/efficiency/{objective_name}"}
