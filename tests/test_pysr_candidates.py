"""Tests for PySR front extraction + candidate enumeration.

Uses synthetic pandas fronts — no PySR / Julia / GPU.
"""

from __future__ import annotations

import sympy
import pandas as pd
import pytest

from pipeline.errors import PipelineError
from pipeline.pysr_stage import (
    _prepare_pysr_operators,
    enumerate_candidates,
    extract_fronts,
)


x0 = sympy.symbols("x0")


# ---------------------------------------------------------------------------
# _prepare_pysr_operators (PySR-free operator wiring)
# ---------------------------------------------------------------------------


def test_prepare_operators_frac_inline_def_and_sympy_mapping() -> None:
    binary, unary, mappings = _prepare_pysr_operators(
        ["+", "min", "max"], ["sin", "frac"], None
    )
    # frac becomes its Julia inline definition; others pass through.
    assert unary == ["sin", "frac(x) = x - floor(x)"]
    assert binary == ["+", "min", "max"]
    # Only configured overrides are registered, mapped to the right SymPy class.
    assert set(mappings) == {"min", "max", "frac"}
    assert mappings["min"] is sympy.Min
    assert mappings["max"] is sympy.Max
    assert mappings["frac"] is sympy.frac


def test_prepare_operators_no_overrides_when_not_configured() -> None:
    binary, unary, mappings = _prepare_pysr_operators(["+", "-"], ["sin", "cos"], None)
    assert unary == ["sin", "cos"]
    assert binary == ["+", "-"]
    assert mappings == {}


def test_prepare_operators_user_mappings_win() -> None:
    sentinel = object()
    _, _, mappings = _prepare_pysr_operators(
        ["min"], [], {"min": sentinel, "inv": sentinel}
    )
    assert mappings["min"] is sentinel  # user override beats the default Min
    assert mappings["inv"] is sentinel  # extra user mappings are preserved


def _front(rows: list[tuple]) -> pd.DataFrame:
    """rows: (complexity, loss, score, equation, sympy_expr)."""
    return pd.DataFrame(
        [
            {
                "complexity": c,
                "loss": loss,
                "score": score,
                "equation": eq,
                "sympy_format": sp,
            }
            for (c, loss, score, eq, sp) in rows
        ]
    )


def _single_front() -> pd.DataFrame:
    return _front(
        [
            (1, 1.0, 0.0, "1.0", sympy.Float(1.0)),
            (4, 0.02, 6.0, "x0*sin(x0)", x0 * sympy.sin(x0)),
            (
                6,
                0.019,
                0.1,
                "1.006*x0*sin(x0)",
                sympy.Float(1.006) * x0 * sympy.sin(x0),
            ),
        ]
    )


class _FakeModel:
    def __init__(self, equations) -> None:
        self.equations_ = equations


def test_extract_fronts_single_output() -> None:
    f = _single_front()
    fronts = extract_fronts(_FakeModel(f), fan_out=1)
    assert len(fronts) == 1
    assert fronts[0] is f


def test_extract_fronts_multi_output() -> None:
    f = _single_front()
    fronts = extract_fronts(_FakeModel([f, f]), fan_out=2)
    assert len(fronts) == 2


def test_extract_fronts_mismatch_raises() -> None:
    f = _single_front()
    with pytest.raises(PipelineError):
        extract_fronts(_FakeModel([f, f]), fan_out=3)


def test_rank_align_single_output_enumerates_whole_front() -> None:
    cands = enumerate_candidates(
        [_single_front()], strategy="rank_align", max_candidates=None
    )
    assert [c.trial_id for c in cands] == [
        "trial_pysr_0000",
        "trial_pysr_0001",
        "trial_pysr_0002",
    ]
    # Sorted by complexity ascending.
    assert [c.total_complexity for c in cands] == [1, 4, 6]
    assert cands[1].picks[0].equation == "x0*sin(x0)"


def test_rank_align_multi_output_truncates_to_shortest() -> None:
    long = _single_front()  # 3 rows
    short = _front(
        [
            (1, 2.0, 0.0, "0.5", sympy.Float(0.5)),
            (3, 0.1, 1.0, "cos(x0)", sympy.cos(x0)),
        ]
    )
    cands = enumerate_candidates(
        [long, short], strategy="rank_align", max_candidates=None
    )
    assert len(cands) == 2  # min(3, 2)
    assert len(cands[0].picks) == 2
    assert cands[0].total_complexity == 1 + 1  # rank-0 of each
    assert cands[1].total_complexity == 4 + 3  # rank-1 of each


def test_best_strategy_picks_highest_score() -> None:
    cands = enumerate_candidates(
        [_single_front()], strategy="best", max_candidates=None
    )
    assert len(cands) == 1
    assert cands[0].picks[0].equation == "x0*sin(x0)"  # score 6.0 is the max


def test_max_candidates_caps_count() -> None:
    cands = enumerate_candidates(
        [_single_front()], strategy="rank_align", max_candidates=2
    )
    assert len(cands) == 2


def test_exhaustive_strategy_not_implemented() -> None:
    with pytest.raises(PipelineError):
        enumerate_candidates(
            [_single_front()], strategy="exhaustive", max_candidates=None
        )
