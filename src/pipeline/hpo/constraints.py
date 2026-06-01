"""HPO outcome constraints (Ax-only).

Three explicit, optional numeric constraints — no regex grammar:

- ``speedup_min`` — require ``speedup >= value``      (single + multi)
- ``error_max``   — require ``error <= value``        (single + multi)
- ``score_min``   — require ``objective_score >= value`` (**single-objective only**)

All are optional; absence means the constraint is inactive. By default no
constraints are active. Constraints require ``optimizer='ax'`` (validated in
:mod:`pipeline.config`).

In multi-objective runs ``speedup``/``error`` are the objectives, so
``speedup_min``/``error_max`` constrain them directly; ``score_min`` is rejected
because there is no scalar score. In single-objective runs the objective is
``objective_score``; ``score_min`` constrains it, while ``speedup_min``/
``error_max`` become extra metrics Ax must observe to model the constraint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..errors import PipelineError

# Metric key reported to Ax for the single-objective scalar (mirrors
# ``ax_backend._SINGLE_OBJECTIVE_METRIC``).
_SCORE_METRIC = "objective_score"

# Recognised constraint keys → reject anything else for a clear error.
_VALID_KEYS = frozenset({"speedup_min", "error_max", "score_min"})


@dataclass
class ConstraintsSpec:
    """The (optional) outcome constraints for one HPO run."""

    speedup_min: float | None = None
    error_max: float | None = None
    score_min: float | None = None  # single-objective only

    @property
    def empty(self) -> bool:
        return (
            self.speedup_min is None
            and self.error_max is None
            and self.score_min is None
        )

    @property
    def constrained_metrics(self) -> set[str]:
        """Metric keys Ax must receive in ``complete_trial`` to model these.

        For multi-objective the objective metrics (error/speedup) are reported
        anyway; this matters mainly for single-objective runs that additionally
        constrain speedup and/or error.
        """
        metrics: set[str] = set()
        if self.speedup_min is not None:
            metrics.add("speedup")
        if self.error_max is not None:
            metrics.add("error")
        if self.score_min is not None:
            metrics.add(_SCORE_METRIC)
        return metrics

    def outcome_ax_strings(self) -> list[str]:
        """Ax ``outcome_constraints`` strings for the active constraints."""
        out: list[str] = []
        if self.speedup_min is not None:
            out.append(f"speedup >= {self.speedup_min}")
        if self.error_max is not None:
            out.append(f"error <= {self.error_max}")
        if self.score_min is not None:
            out.append(f"{_SCORE_METRIC} >= {self.score_min}")
        return out

    def is_feasible(self, metrics: dict[str, float]) -> bool:
        return not self.violations(metrics)

    def violations(self, metrics: dict[str, float]) -> list[str]:
        """Human-readable strings for each constraint the metrics violate.

        A constraint whose metric is missing from ``metrics`` counts as a
        violation (defensive — we cannot prove feasibility).
        """
        out: list[str] = []
        if self.speedup_min is not None:
            value = metrics.get("speedup")
            if value is None or float(value) < self.speedup_min:
                out.append(f"speedup >= {self.speedup_min}")
        if self.error_max is not None:
            value = metrics.get("error")
            if value is None or float(value) > self.error_max:
                out.append(f"error <= {self.error_max}")
        if self.score_min is not None:
            value = metrics.get(_SCORE_METRIC)
            if value is None or float(value) < self.score_min:
                out.append(f"{_SCORE_METRIC} >= {self.score_min}")
        return out

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.speedup_min is not None:
            out["speedup_min"] = self.speedup_min
        if self.error_max is not None:
            out["error_max"] = self.error_max
        if self.score_min is not None:
            out["score_min"] = self.score_min
        return out

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any] | None, objective_mode: str
    ) -> "ConstraintsSpec":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise PipelineError("hpo.constraints must be an object.")

        unknown = set(raw) - _VALID_KEYS
        if unknown:
            raise PipelineError(
                f"hpo.constraints has unknown key(s) {sorted(unknown)}. "
                f"Valid keys: {sorted(_VALID_KEYS)}."
            )

        spec = cls(
            speedup_min=_optional_float(raw, "speedup_min"),
            error_max=_optional_float(raw, "error_max"),
            score_min=_optional_float(raw, "score_min"),
        )

        if spec.score_min is not None and objective_mode == "multi":
            raise PipelineError(
                "hpo.constraints.score_min is only valid for single-objective BO. "
                "In multi-objective mode speedup and error are the objectives — "
                "constrain them via speedup_min / error_max instead."
            )
        return spec


def _optional_float(raw: dict[str, Any], key: str) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineError(f"hpo.constraints.{key} must be a number.")
    return float(value)
