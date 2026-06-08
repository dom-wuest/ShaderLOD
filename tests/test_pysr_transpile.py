"""Unit tests for the PySR/SymPy -> Slang transpiler.

Pure Python — no GPU, no Julia, no PySR import.
"""

from __future__ import annotations

import sympy
import pytest

from shader_parsing.pysr_transpile import UnsupportedExpressionError, sympy_to_slang


x0, x1 = sympy.symbols("x0 x1")
ALLOWED = {"sin", "cos", "exp", "sqrt", "tanh", "abs", "log"}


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


def test_unknown_function_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.gamma(x0))


def test_function_outside_allowed_set_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.cos(x0), allowed_funcs={"sin"})


def test_sqrt_outside_allowed_set_rejected() -> None:
    with pytest.raises(UnsupportedExpressionError):
        sympy_to_slang(sympy.sqrt(x0), allowed_funcs={"sin"})
