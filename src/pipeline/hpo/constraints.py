"""HPO constraint parsing.

Two grammars:

- **Outcome constraint** — ``"<metric> <op> <number>"`` where
  ``<metric>`` ∈ {``error``, ``speedup``} and ``<op>`` ∈
  {``<=``, ``<``, ``>=``, ``>``, ``==``}. Passed verbatim to Ax's
  ``configure_optimization(outcome_constraints=...)``.
- **Parameter constraint** — linear-in-named-parameters string like
  ``"a * x + b * y <= k"``. Identifiers must match :class:`ParameterSpec`
  names; passed verbatim to Ax's ``configure_experiment(parameter_constraints=...)``.

Only the *recognition* and basic structural validation happens here.
Numeric solving is Ax's job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..errors import PipelineError

VALID_OUTCOME_METRICS: frozenset[str] = frozenset({"error", "speedup"})
_OUTCOME_OPS = ("<=", ">=", "<", ">", "==")
_OUTCOME_RE = re.compile(
    r"^\s*(?P<metric>[A-Za-z_][A-Za-z_0-9]*)\s*"
    r"(?P<op><=|>=|<|>|==)\s*"
    r"(?P<rhs>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)

# Identifier and signed-numeric coefficient — anything else and we reject.
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_PARAM_OPS = ("<=", ">=")


@dataclass
class OutcomeConstraint:
    metric: str
    op: str
    rhs: float
    raw: str

    @classmethod
    def parse(cls, raw: str) -> "OutcomeConstraint":
        m = _OUTCOME_RE.match(raw)
        if m is None:
            raise PipelineError(
                f"Outcome constraint '{raw}' is not of the form "
                f"'<metric> <op> <number>' (op ∈ {_OUTCOME_OPS})."
            )
        metric = m.group("metric")
        if metric not in VALID_OUTCOME_METRICS:
            raise PipelineError(
                f"Outcome constraint '{raw}': unknown metric '{metric}'. "
                f"Valid: {sorted(VALID_OUTCOME_METRICS)}."
            )
        return cls(
            metric=metric, op=m.group("op"), rhs=float(m.group("rhs")), raw=raw.strip()
        )

    def to_ax_string(self) -> str:
        return self.raw


@dataclass
class ParameterConstraint:
    """Linear inequality over a subset of parameter names."""

    referenced_names: list[str]
    op: str
    raw: str

    @classmethod
    def parse(cls, raw: str, parameter_names: set[str]) -> "ParameterConstraint":
        # Reject anything but linear forms: no exponents, no division, no nested
        # parens. Multiplication is only allowed between a numeric coefficient
        # and an identifier — ``a*x + b*y`` is fine, ``x*y`` is not.
        if any(ch in raw for ch in "^/"):
            raise PipelineError(
                f"Parameter constraint '{raw}' is not linear "
                "(division/exponent not supported)."
            )
        op_matches = [op for op in _PARAM_OPS if op in raw]
        if len(op_matches) != 1:
            raise PipelineError(
                f"Parameter constraint '{raw}' must contain exactly one of "
                f"{_PARAM_OPS}."
            )
        op = op_matches[0]
        lhs, _, _ = raw.partition(op)

        referenced: list[str] = []
        for token in re.split(r"[+\-]", lhs):
            token = token.strip()
            if not token:
                continue
            # token is either "<coef>*<name>", "<coef> <name>", or "<name>"
            # Reject "<name> * <name>" (non-linear).
            if "*" in token:
                left, _, right = token.partition("*")
                left = left.strip()
                right = right.strip()
                if _IDENT_RE.fullmatch(left) and _IDENT_RE.fullmatch(right):
                    raise PipelineError(
                        f"Parameter constraint '{raw}' is not linear: "
                        f"'{left} * {right}' multiplies two identifiers."
                    )
                ident_part = right if _IDENT_RE.fullmatch(right) else left
            else:
                ident_part = token
            idents = _IDENT_RE.findall(ident_part)
            for ident in idents:
                if ident in parameter_names and ident not in referenced:
                    referenced.append(ident)
                elif ident not in parameter_names and not _looks_numeric(ident):
                    raise PipelineError(
                        f"Parameter constraint '{raw}' references unknown "
                        f"identifier '{ident}'. Known parameters: "
                        f"{sorted(parameter_names)}."
                    )
        if not referenced:
            raise PipelineError(
                f"Parameter constraint '{raw}' does not reference any declared "
                f"parameter (known: {sorted(parameter_names)})."
            )
        return cls(referenced_names=referenced, op=op, raw=raw.strip())

    def to_ax_string(self) -> str:
        return self.raw


def _looks_numeric(token: str) -> bool:
    try:
        float(token)
    except (TypeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------


@dataclass
class ConstraintsSpec:
    outcome: list[OutcomeConstraint] = field(default_factory=list)
    parameter: list[ParameterConstraint] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.outcome and not self.parameter

    def outcome_ax_strings(self) -> list[str]:
        return [c.to_ax_string() for c in self.outcome]

    def parameter_ax_strings(self) -> list[str]:
        return [c.to_ax_string() for c in self.parameter]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.outcome:
            out["outcome"] = [c.raw for c in self.outcome]
        if self.parameter:
            out["parameter"] = [c.raw for c in self.parameter]
        return out

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any] | None, parameter_names: set[str]
    ) -> "ConstraintsSpec":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise PipelineError("hpo.constraints must be an object.")
        outcome_raw = raw.get("outcome", [])
        parameter_raw = raw.get("parameter", [])
        if not isinstance(outcome_raw, list):
            raise PipelineError("hpo.constraints.outcome must be a list of strings.")
        if not isinstance(parameter_raw, list):
            raise PipelineError("hpo.constraints.parameter must be a list of strings.")
        outcome = [OutcomeConstraint.parse(str(s)) for s in outcome_raw]
        parameter = [
            ParameterConstraint.parse(str(s), parameter_names) for s in parameter_raw
        ]
        return cls(outcome=outcome, parameter=parameter)
