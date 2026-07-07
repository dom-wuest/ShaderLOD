"""Unit tests for the PySR/SymPy -> Slang transpiler.

Pure Python — no GPU, no Julia, no PySR import.
"""

from __future__ import annotations

import sympy
import pytest

from shader_parsing.pysr_transpile import UnsupportedExpressionError, sympy_to_slang


x0, x1 = sympy.symbols("x0 x1")
ALLOWED = {"sin", "cos", "exp", "sqrt", "tanh", "abs", "log"}
# Superset used when exercising the added operators.
ALLOWED_EXT = ALLOWED | {"acos", "tan", "frac", "min", "max", "mod", "pow"}


def test_basic_arithmetic_and_symbols() -> None:
    assert sympy_to_slang(x0 + x1, allowed_funcs=ALLOWED) == "x0 + x1"
    assert sympy_to_slang(x0 / x1, allowed_funcs=ALLOWED) == "x0/x1"


def test_known_function_passthrough() -> None:
    assert sympy_to_slang(sympy.sin(x0), allowed_funcs=ALLOWED) == "sin(x0)"
    assert sympy_to_slang(sympy.tanh(x0), allowed_funcs=ALLOWED) == "tanh(x0)"
    assert sympy_to_slang(sympy.exp(x0), allowed_funcs=ALLOWED) == "exp(x0)"
    assert sympy_to_slang(sympy.log(x0), allowed_funcs=ALLOWED) == "log(x0)"


def test_abs_maps_to_slang_abs_not_fabs() -> None:
    out = sympy_to_slang(sympy.Abs(x1), allowed_funcs=ALLOWED)
    assert out == "abs(x1)"
    assert "fabs" not in out


def test_sqrt_emitted_as_sqrt() -> None:
    assert sympy_to_slang(sympy.sqrt(x0), allowed_funcs=ALLOWED) == "sqrt(x0)"


def test_integer_powers_expand_to_multiplication() -> None:
    assert sympy_to_slang(x0**2, allowed_funcs=ALLOWED) == "x0*x0"
    assert sympy_to_slang(x0**3, allowed_funcs=ALLOWED) == "x0*x0*x0"
    assert sympy_to_slang(x0**4, allowed_funcs=ALLOWED) == "x0*x0*x0*x0"


def test_compound_base_power_is_parenthesised() -> None:
    assert sympy_to_slang((x0 + x1) ** 2, allowed_funcs=ALLOWED) == (
        "(x0 + x1)*(x0 + x1)"
    )


def test_large_and_fractional_powers_use_pow() -> None:
    # Exponent 5 is outside the 2..4 expansion window.
    assert sympy_to_slang(x0**5, allowed_funcs=ALLOWED) == "pow(x0, 5)"
    assert sympy_to_slang(x0**2.5, allowed_funcs=ALLOWED) == "pow(x0, 2.5)"


def test_constants_are_clean_round_trip_literals() -> None:
    out = sympy_to_slang(sympy.Float(0.3) * x0**2 + x0 * sympy.sin(x0))
    assert out == "0.3*x0*x0 + x0*sin(x0)"
    assert "0.2999" not in out


def test_constant_only_expression() -> None:
    assert sympy_to_slang(sympy.Float(1.5)) == "1.5"


def test_acos_and_tan_passthrough() -> None:
    assert sympy_to_slang(sympy.acos(x0), allowed_funcs=ALLOWED_EXT) == "acos(x0)"
    assert sympy_to_slang(sympy.tan(x0), allowed_funcs=ALLOWED_EXT) == "tan(x0)"


def test_frac_maps_to_slang_frac_intrinsic() -> None:
    out = sympy_to_slang(sympy.frac(x0), allowed_funcs=ALLOWED_EXT)
    assert out == "frac(x0)"
    assert "floor" not in out


def test_min_and_max_emit_slang_intrinsics() -> None:
    assert sympy_to_slang(sympy.Min(x0, x1), allowed_funcs=ALLOWED_EXT) == "min(x0, x1)"
    assert sympy_to_slang(sympy.Max(x0, x1), allowed_funcs=ALLOWED_EXT) == "max(x0, x1)"


def test_mod_uses_floored_formula_not_fmod() -> None:
    out = sympy_to_slang(sympy.Mod(x0, x1), allowed_funcs=ALLOWED_EXT)
    assert out == "((x0) - (x1) * floor((x0) / (x1)))"
    assert "fmod" not in out


def test_symbolic_power_uses_pow() -> None:
    assert sympy_to_slang(x0**x1, allowed_funcs=ALLOWED_EXT) == "pow(x0, x1)"


@pytest.mark.parametrize(
    "expr, allowed",
    [
        (sympy.Min(x0, x1), {"max"}),
        (sympy.Max(x0, x1), {"min"}),
        (sympy.Mod(x0, x1), {"sin"}),
        (sympy.acos(x0), {"sin"}),
        (sympy.frac(x0), {"sin"}),
    ],
)
def test_added_operators_outside_allowed_set_rejected(expr, allowed) -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(expr, allowed_funcs=allowed)


def test_unknown_function_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.gamma(x0))


def test_function_outside_allowed_set_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.cos(x0), allowed_funcs={"sin"})


def test_sqrt_outside_allowed_set_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.sqrt(x0), allowed_funcs={"sin"})
