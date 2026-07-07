"""Transpile a PySR/SymPy expression into a Slang expression string.

PySR exports each discovered expression as a SymPy expression over the feature
symbols ``x0, x1, …`` (one per flattened input float, in
:meth:`FunctionInfo.expand_inputs` order). :func:`sympy_to_slang` turns such an
expression into a Slang/HLSL-compatible scalar expression that the shader
generator inlines as the target function body.

Design notes
------------
* Pure ``sympy.Expr`` -> ``str``; no GPU, no Julia, no PySR import — so it is
  cheap to unit-test in isolation.
* Validation is a pre-walk over the expression tree: every function (and the
  implicit ``sqrt`` behind ``Pow(x, 1/2)``) must be Slang-translatable and, when
  ``allowed_funcs`` is given, a member of that set. Otherwise
  :class:`UnsupportedExpressionError` is raised — which the stage converts into a
  per-candidate :class:`TrialFailure` rather than aborting the whole run.
* Emission is built on :class:`sympy.printing.c.C99CodePrinter` (Slang's scalar
  math is C-like) with two deviations:
    - ``Abs`` -> ``abs`` (Slang's intrinsic; C's printer emits ``fabs``);
    - small integer powers ``x**2 .. x**4`` expand to repeated multiplication
      (cheaper on a GPU than ``pow`` and side-steps integer-literal issues);
      ``sqrt``/reciprocal-sqrt are emitted explicitly as ``sqrt(...)``.
"""

from __future__ import annotations

from functools import reduce

import sympy
from sympy.printing.c import C99CodePrinter


class UnsupportedExpressionError(ValueError):
    """Raised when an expression contains a node with no Slang translation."""


# SymPy function class name -> Slang intrinsic name.
_FUNC_MAP: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "acos": "acos",
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "tanh": "tanh",
    "Abs": "abs",
    "frac": "frac",
}


def _require_allowed(name: str, allowed: set[str] | None) -> None:
    if allowed is not None and name not in allowed:
        raise UnsupportedExpressionError(
            f"'{name}' is not in the allowed operator set {sorted(allowed)}"
        )


def _validate(expr: sympy.Expr, allowed: set[str] | None) -> None:
    """Reject any function / sqrt outside the translatable (and allowed) set."""
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Pow) and node.exp in (sympy.S.Half, -sympy.S.Half):
            if allowed is not None and "sqrt" not in allowed:
                raise UnsupportedExpressionError(
                    f"'sqrt' is not in the allowed operator set {sorted(allowed)}"
                )
        # Min/Max are not sympy.Function subclasses; Mod is, but has no
        # single-intrinsic _FUNC_MAP entry — handle all three explicitly before
        # the generic Function branch so they resolve to their Slang printers.
        elif isinstance(node, sympy.Min):
            _require_allowed("min", allowed)
        elif isinstance(node, sympy.Max):
            _require_allowed("max", allowed)
        elif isinstance(node, sympy.Mod):
            _require_allowed("mod", allowed)
        elif isinstance(node, sympy.Function):
            name = type(node).__name__
            target = _FUNC_MAP.get(name)
            if target is None:
                raise UnsupportedExpressionError(
                    f"no Slang translation for function '{name}'"
                )
            if allowed is not None and target not in allowed:
                raise UnsupportedExpressionError(
                    f"function '{target}' is not in the allowed operator set "
                    f"{sorted(allowed)}"
                )


class _SlangPrinter(C99CodePrinter):
    """C99 printer specialised for Slang scalar expressions."""

    def __init__(self) -> None:
        # 15 significant digits round-trips a float64 without exposing the
        # binary-noise tail (e.g. keeps 0.3 as "0.3" rather than 0.2999…).
        super().__init__(settings={"precision": 15})

    def _print_Float(self, expr: sympy.Float) -> str:
        # Python's repr gives the shortest string that round-trips a float64,
        # so constants stay faithful but clean (0.3, not 0.2999999999999999).
        return repr(float(expr))

    def _print_Abs(self, expr: sympy.Expr) -> str:
        return f"abs({self._print(expr.args[0])})"

    def _print_frac(self, expr: sympy.Expr) -> str:
        # Slang intrinsic frac(x) == x - floor(x), matching SymPy's frac.
        return f"frac({self._print(expr.args[0])})"

    def _print_Min(self, expr: sympy.Expr) -> str:
        # Slang min() is binary; nest for the (rare) n-ary case.
        args = [self._print(a) for a in expr.args]
        return reduce(lambda a, b: f"min({a}, {b})", args)

    def _print_Max(self, expr: sympy.Expr) -> str:
        args = [self._print(a) for a in expr.args]
        return reduce(lambda a, b: f"max({a}, {b})", args)

    def _print_Mod(self, expr: sympy.Expr) -> str:
        # Floored modulo matching SymPy's Mod (result takes the divisor's sign).
        # Slang's fmod is truncated, so emit the explicit floor formula instead.
        a = self._print(expr.args[0])
        b = self._print(expr.args[1])
        return f"(({a}) - ({b}) * floor(({a}) / ({b})))"

    def _print_Pow(self, expr: sympy.Pow) -> str:
        base, exp = expr.base, expr.exp

        # sqrt / rsqrt: SymPy stores these as Pow(x, +/-1/2).
        if exp == sympy.S.Half:
            return f"sqrt({self._print(base)})"
        if exp == -sympy.S.Half:
            return f"(1.0 / sqrt({self._print(base)}))"

        # Small integer powers -> repeated multiply (GPU-cheap, no pow()).
        if exp.is_Integer:
            n = int(exp)
            if n == 0:
                return "1.0"
            if n == 1:
                return self._print(base)
            b = self.parenthesize(base, 60)  # force grouping above Mul precedence
            if 2 <= n <= 4:
                return "*".join([b] * n)
            if -4 <= n <= -1:
                denom = "*".join([b] * (-n))
                return f"(1.0 / {denom})" if -n == 1 else f"(1.0 / ({denom}))"

        # General fallthrough: pow(base, exp).
        return f"pow({self._print(base)}, {self._print(exp)})"


def sympy_to_slang(expr: sympy.Expr, *, allowed_funcs: set[str] | None = None) -> str:
    """Return a Slang scalar expression equivalent to *expr*.

    Parameters
    ----------
    expr
        A SymPy expression over symbols ``x0, x1, …`` (and numeric constants).
    allowed_funcs
        Optional set of permitted Slang intrinsic names (e.g.
        ``{"sin", "cos", "sqrt"}``, matching ``model.pysr.unary_operators``).
        When given, any function outside the set raises
        :class:`UnsupportedExpressionError`.

    Raises
    ------
    UnsupportedExpressionError
        If the expression contains a node with no Slang translation, or a
        function not in *allowed_funcs*.
    """
    expr = sympy.sympify(expr)
    _validate(expr, allowed_funcs)
    return _SlangPrinter().doprint(expr)
