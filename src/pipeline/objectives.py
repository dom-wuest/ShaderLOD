"""Sweep optimisation objectives for the surrogate pipeline.

All objectives implement :class:`ScalarObjective` and are *maximised*. To
minimise the error scalar, use :class:`NegError` (``name="neg_error"``),
which returns ``-error``. The error scalar can be MSE or FLIP depending on
:attr:`EvaluationConfig.metric`. Objectives that bake in MSE-specific math
(e.g. PSNR) declare ``requires_metric`` to constrain the metric choice.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

_EPS = 1e-10


class ScalarObjective(ABC):
    """Interface for a scalar sweep objective (always maximised)."""

    # When non-None, validation rejects pipelines whose evaluation.metric
    # does not start with one of these prefixes (e.g. "mse" for PSNR-based
    # objectives that assume power-ratio semantics).
    requires_metric: tuple[str, ...] | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Config-facing identifier string."""

    @property
    @abstractmethod
    def equation(self) -> str:
        """Human-readable formula, e.g. 'speedup / error'."""

    @property
    @abstractmethod
    def latex(self) -> str:
        """LaTeX formula string for embedding in plots."""

    @property
    def params(self) -> dict[str, float]:
        """Hyperparameters used by this objective (empty if none)."""
        return {}

    @abstractmethod
    def evaluate(self, error: float, speedup: float) -> float:
        """Compute the scalar objective value (higher is always better).

        ``error`` is the trajectory-mean of the configured texture metric
        (MSE or FLIP); both are lower-better scalars in [0, 1].
        """


# ---------------------------------------------------------------------------
# Concrete implementations
# ---------------------------------------------------------------------------


class NegError(ScalarObjective):
    @property
    def name(self) -> str:
        return "neg_error"

    @property
    def equation(self) -> str:
        return "-error"

    @property
    def latex(self) -> str:
        return r"-\text{error}"

    def evaluate(self, error: float, speedup: float) -> float:
        return -error


class SpeedupOnly(ScalarObjective):
    @property
    def name(self) -> str:
        return "speedup_only"

    @property
    def equation(self) -> str:
        return "speedup"

    @property
    def latex(self) -> str:
        return r"\text{speedup}"

    def evaluate(self, error: float, speedup: float) -> float:
        return speedup


class SpeedupOverError(ScalarObjective):
    @property
    def name(self) -> str:
        return "speedup_over_error"

    @property
    def equation(self) -> str:
        return "speedup / error"

    @property
    def latex(self) -> str:
        return r"\frac{\text{speedup}}{\text{error}}"

    def evaluate(self, error: float, speedup: float) -> float:
        return speedup / max(error, _EPS)


class SpeedupLogError(ScalarObjective):
    @property
    def name(self) -> str:
        return "speedup_log_error"

    @property
    def equation(self) -> str:
        return "speedup · −log₁₀(error)"

    @property
    def latex(self) -> str:
        return r"\text{speedup} \cdot (-\log_{10}(\text{error}))"

    def evaluate(self, error: float, speedup: float) -> float:
        return speedup * (-math.log10(max(error, _EPS)))


class LogSpeedupScaled(ScalarObjective):
    def __init__(self, k: float = 50.0) -> None:
        self._k = k

    @property
    def name(self) -> str:
        return "log_speedup_scaled"

    @property
    def equation(self) -> str:
        return f"log₁₀(speedup) / (1 + {self._k:g}·error)"

    @property
    def latex(self) -> str:
        return (
            rf"\frac{{\log_{{10}}(\text{{speedup}})}}"
            rf"{{1 + {self._k:g}\cdot\text{{error}}}}"
        )

    @property
    def params(self) -> dict[str, float]:
        return {"k": self._k}

    def evaluate(self, error: float, speedup: float) -> float:
        return math.log10(max(speedup, _EPS)) / (1.0 + self._k * max(error, _EPS))


class LogSpeedupPsnr(ScalarObjective):
    # PSNR is a power-ratio metric defined only for MSE-family errors;
    # the pipeline rejects this objective when the metric is FLIP.
    requires_metric: tuple[str, ...] | None = ("mse",)

    @property
    def name(self) -> str:
        return "log_speedup_psnr"

    @property
    def equation(self) -> str:
        return "log₁₀(speedup) · PSNR"

    @property
    def latex(self) -> str:
        return r"\log_{10}(\text{speedup}) \cdot \text{PSNR}"

    def evaluate(self, error: float, speedup: float) -> float:
        psnr = 10.0 * math.log10(1.0 / max(error, _EPS))
        return math.log10(max(speedup, _EPS)) * psnr


class Additive(ScalarObjective):
    def __init__(self, k: float = 1.0) -> None:
        self._k = k

    @property
    def name(self) -> str:
        return "additive"

    @property
    def equation(self) -> str:
        return f"speedup − {self._k:g}·error"

    @property
    def latex(self) -> str:
        return rf"\text{{speedup}} - {self._k:g}\cdot\text{{error}}"

    @property
    def params(self) -> dict[str, float]:
        return {"k": self._k}

    def evaluate(self, error: float, speedup: float) -> float:
        return speedup - self._k * error


class ClampedSpeedupLogError(ScalarObjective):
    @property
    def name(self) -> str:
        return "clamped_speedup_log_error"

    @property
    def equation(self) -> str:
        return "max(speedup−1, 0) · −log₁₀(error)"

    @property
    def latex(self) -> str:
        return r"\max(\text{speedup}-1,\,0) \cdot (-\log_{10}(\text{error}))"

    def evaluate(self, error: float, speedup: float) -> float:
        return max(speedup - 1.0, 0.0) * (-math.log10(max(error, _EPS)))


class SpeedupMinus1LogError(ScalarObjective):
    @property
    def name(self) -> str:
        return "speedup_minus1_log_error"

    @property
    def equation(self) -> str:
        return "(speedup−1) · −log₁₀(error)"

    @property
    def latex(self) -> str:
        return r"(\text{speedup}-1) \cdot (-\log_{10}(\text{error}))"

    def evaluate(self, error: float, speedup: float) -> float:
        return (speedup - 1.0) * (-math.log10(max(error, _EPS)))


# ---------------------------------------------------------------------------
# Registry and factory
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type[ScalarObjective]] = {
    "neg_error": NegError,
    "speedup_only": SpeedupOnly,
    "speedup_over_error": SpeedupOverError,
    "speedup_log_error": SpeedupLogError,
    "log_speedup_scaled": LogSpeedupScaled,
    "log_speedup_psnr": LogSpeedupPsnr,
    "clamped_speedup_log_error": ClampedSpeedupLogError,
    "speedup_minus1_log_error": SpeedupMinus1LogError,
    "additive": Additive,
}

# Backward-compat aliases for resolved_config.json files written by old runs.
# `neg_mse` and `mse_mean` predate the generic rename and remain valid input.
_ALIASES: dict[str, str] = {"mse_mean": "neg_error", "neg_mse": "neg_error"}

VALID_OBJECTIVE_NAMES: frozenset[str] = frozenset(_REGISTRY) | frozenset(_ALIASES)


def build_objective(name: str, params: dict[str, Any] | None = None) -> ScalarObjective:
    """Instantiate a :class:`ScalarObjective` by name.

    ``params`` may carry objective-specific hyperparameters, e.g. ``{"k": 50.0}``
    for :class:`LogSpeedupScaled`.  Unknown keys are ignored.
    """
    resolved = _ALIASES.get(name, name)
    cls = _REGISTRY.get(resolved)
    if cls is None:
        raise ValueError(
            f"Unknown objective {name!r}. Valid names: {sorted(VALID_OBJECTIVE_NAMES)}"
        )
    if resolved == "log_speedup_scaled":
        k = float((params or {}).get("k", 50.0))
        return LogSpeedupScaled(k=k)
    if resolved == "additive":
        k = float((params or {}).get("k", 1.0))
        return Additive(k=k)
    return cls()


def all_objectives(k: float = 50.0) -> list[ScalarObjective]:
    """Return one instance of every registered objective with default params."""
    return [build_objective(n, {"k": k}) for n in _REGISTRY]


def sweep_metric_for_objective(obj: ScalarObjective) -> dict[str, str]:
    """Return the W&B sweep metric dict for the given objective (always maximise)."""
    return {"goal": "maximize", "name": f"eval/objectives/{obj.name}"}
