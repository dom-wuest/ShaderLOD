"""Typed parameter-space spec shared by all HPO backends.

Each :class:`ParameterSpec` declares one hyperparameter's domain. The
converters :meth:`ParameterSpec.to_wandb_dict` and
:meth:`ParameterSpec.to_ax_config` emit the backend-specific representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..errors import PipelineError

_VALID_TYPES = {"float", "int", "categorical"}
_VALID_SCALING = {"linear", "log"}


@dataclass
class ParameterSpec:
    name: str
    type: str  # "float" | "int" | "categorical"
    bounds: tuple[float, float] | None = None
    choices: list[Any] | None = None
    scaling: str = "linear"  # "linear" | "log"
    # Categorical hint for Ax. Numeric int-choice is always treated as ordered.
    ordered: bool = True

    # ---------------------------------------------------------------------
    # Validation
    # ---------------------------------------------------------------------

    def validate(self) -> None:
        if self.type not in _VALID_TYPES:
            raise PipelineError(
                f"parameter '{self.name}': unknown type '{self.type}'. "
                f"Valid: {sorted(_VALID_TYPES)}."
            )
        if self.scaling not in _VALID_SCALING:
            raise PipelineError(
                f"parameter '{self.name}': unknown scaling '{self.scaling}'. "
                f"Valid: {sorted(_VALID_SCALING)}."
            )
        has_bounds = self.bounds is not None
        has_choices = self.choices is not None
        if has_bounds == has_choices:
            raise PipelineError(
                f"parameter '{self.name}': exactly one of 'bounds' or 'choices' "
                f"must be set."
            )
        if self.type == "categorical" and has_bounds:
            raise PipelineError(
                f"parameter '{self.name}': categorical parameters use 'choices', "
                f"not 'bounds'."
            )
        if self.scaling == "log" and self.type != "float":
            raise PipelineError(
                f"parameter '{self.name}': scaling='log' is only valid for "
                f"float parameters."
            )
        if has_bounds:
            lo, hi = self.bounds  # type: ignore[misc]
            if lo >= hi:
                raise PipelineError(
                    f"parameter '{self.name}': bounds [{lo}, {hi}] invalid (lo >= hi)."
                )
            if self.scaling == "log" and lo <= 0.0:
                raise PipelineError(
                    f"parameter '{self.name}': log-scaling requires strictly "
                    f"positive bounds, got [{lo}, {hi}]."
                )
        if has_choices:
            if not self.choices:
                raise PipelineError(
                    f"parameter '{self.name}': 'choices' must be a non-empty list."
                )
            if self.type == "int" and not all(
                isinstance(v, int) and not isinstance(v, bool) for v in self.choices
            ):
                raise PipelineError(
                    f"parameter '{self.name}': int-typed choices must all be ints."
                )
            if self.type == "categorical" and not all(
                isinstance(v, str) for v in self.choices
            ):
                raise PipelineError(
                    f"parameter '{self.name}': categorical choices must all be strings."
                )

    def validate_value(self, value: Any, *, context: str) -> None:
        """Reject a value that falls outside this parameter's domain/type.

        Used to check warm-start seeds *before* handing them to Ax, which
        silently attaches out-of-domain points (only a RuntimeWarning) instead
        of raising. ``context`` is a caller-supplied label for the error text.
        """
        if isinstance(value, bool):
            raise PipelineError(f"{context}: booleans are not valid values.")
        if self.type == "categorical":
            if not isinstance(value, str):
                raise PipelineError(f"{context}: must be a string (categorical).")
            if value not in (self.choices or []):
                raise PipelineError(
                    f"{context}: '{value}' not in choices {self.choices}."
                )
            return
        if self.type == "int":
            if not isinstance(value, int):
                raise PipelineError(f"{context}: must be an int, got {value!r}.")
            numeric: float = float(value)
        else:  # float
            if not isinstance(value, (int, float)):
                raise PipelineError(f"{context}: must be a number, got {value!r}.")
            numeric = float(value)
        if self.bounds is not None:
            lo, hi = self.bounds
            if not (lo <= numeric <= hi):
                raise PipelineError(f"{context}: {value} out of bounds [{lo}, {hi}].")
        elif int(value) not in [int(c) for c in (self.choices or [])]:
            raise PipelineError(f"{context}: {value} not in choices {self.choices}.")

    # ---------------------------------------------------------------------
    # JSON ↔ dataclass
    # ---------------------------------------------------------------------

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ParameterSpec":
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise PipelineError("hpo.parameters: each entry must have a string 'name'.")
        ptype = raw.get("type")
        if not isinstance(ptype, str):
            raise PipelineError(
                f"hpo.parameters[{name}]: missing 'type' (one of {sorted(_VALID_TYPES)})."
            )
        bounds_raw = raw.get("bounds")
        bounds: tuple[float, float] | None = None
        if bounds_raw is not None:
            if not isinstance(bounds_raw, (list, tuple)) or len(bounds_raw) != 2:
                raise PipelineError(
                    f"hpo.parameters[{name}]: 'bounds' must be [lo, hi]."
                )
            bounds = (float(bounds_raw[0]), float(bounds_raw[1]))
        choices_raw = raw.get("choices")
        choices: list[Any] | None = None
        if choices_raw is not None:
            if not isinstance(choices_raw, list):
                raise PipelineError(
                    f"hpo.parameters[{name}]: 'choices' must be a list."
                )
            choices = list(choices_raw)
        spec = cls(
            name=name,
            type=ptype,
            bounds=bounds,
            choices=choices,
            scaling=str(raw.get("scaling", "linear")),
            ordered=bool(raw.get("ordered", True)),
        )
        spec.validate()
        return spec

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.bounds is not None:
            out["bounds"] = [self.bounds[0], self.bounds[1]]
        if self.choices is not None:
            out["choices"] = list(self.choices)
        if self.scaling != "linear":
            out["scaling"] = self.scaling
        if self.type == "categorical" and not self.ordered:
            out["ordered"] = False
        return out

    # ---------------------------------------------------------------------
    # Backend emitters
    # ---------------------------------------------------------------------

    def to_wandb_dict(self) -> dict[str, Any]:
        """Emit one entry of a W&B sweep ``parameters`` dict."""
        if self.bounds is not None:
            lo, hi = self.bounds
            if self.type == "float":
                distribution = (
                    "log_uniform_values" if self.scaling == "log" else "uniform"
                )
                return {
                    "min": float(lo),
                    "max": float(hi),
                    "distribution": distribution,
                }
            if self.type == "int":
                return {
                    "min": int(lo),
                    "max": int(hi),
                    "distribution": "int_uniform",
                }
        # choices branch
        return {"values": list(self.choices or [])}

    def to_ax_config(self) -> Any:
        """Emit an Ax parameter config (Range or Choice)."""
        # Import locally so importing this module doesn't require ax-platform.
        from ax.api.configs import ChoiceParameterConfig, RangeParameterConfig

        if self.bounds is not None:
            lo, hi = self.bounds
            scaling = "log" if self.scaling == "log" else None
            return RangeParameterConfig(
                name=self.name,
                parameter_type=self.type,  # "float" | "int"
                bounds=(float(lo), float(hi))
                if self.type == "float"
                else (int(lo), int(hi)),
                scaling=scaling,
            )

        choices = list(self.choices or [])
        if self.type == "int":
            if _is_contiguous_int_run(choices):
                return RangeParameterConfig(
                    name=self.name,
                    parameter_type="int",
                    bounds=(int(min(choices)), int(max(choices))),
                    scaling=None,
                )
            return ChoiceParameterConfig(
                name=self.name,
                parameter_type="int",
                values=[int(v) for v in choices],
                is_ordered=True,
            )

        # categorical
        return ChoiceParameterConfig(
            name=self.name,
            parameter_type="str",
            values=[str(v) for v in choices],
            is_ordered=self.ordered,
        )


def _is_contiguous_int_run(values: list[Any]) -> bool:
    """True when *values* is a permutation of ``range(min, max + 1)``."""
    if not values:
        return False
    ints = sorted(int(v) for v in values)
    return ints == list(range(ints[0], ints[-1] + 1)) and len(ints) >= 2


def parse_parameters(raw: Any) -> list[ParameterSpec]:
    """Parse ``hpo.parameters`` from JSON into a validated list."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PipelineError("hpo.parameters must be a list.")
    out = [ParameterSpec.from_dict(entry) for entry in raw]
    seen: set[str] = set()
    for spec in out:
        if spec.name in seen:
            raise PipelineError(f"hpo.parameters: duplicate name '{spec.name}'.")
        seen.add(spec.name)
    return out
