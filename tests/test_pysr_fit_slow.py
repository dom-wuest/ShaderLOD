"""Slow end-to-end check: a tiny real PySR fit, front extraction, transpile.

Skipped unless RUN_PYSR_SLOW is set (the first run boots/precompiles Julia,
which takes minutes). Run with:  RUN_PYSR_SLOW=1 uv run pytest tests/test_pysr_fit_slow.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_PYSR_SLOW"),
    reason="set RUN_PYSR_SLOW=1 to run the slow PySR/Julia fit",
)


def test_tiny_fit_extract_enumerate_transpile(tmp_path: Path) -> None:
    pytest.importorskip("pysr")
    from pipeline.config import PySRDefaults
    from pipeline.pysr_stage import (
        build_regressor,
        enumerate_candidates,
        extract_fronts,
    )
    from shader_parsing.pysr_transpile import sympy_to_slang

    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(80, 1)).astype(np.float32)
    y = (X[:, 0] * np.sin(X[:, 0])).astype(np.float32)

    defaults = PySRDefaults(
        niterations=3,
        binary_operators=["+", "-", "*"],
        unary_operators=["sin", "cos"],
        parallelism="serial",
        deterministic=True,
        random_state=0,
    )
    model = build_regressor(defaults, tmp_path / "pysr")
    model.fit(X, y)

    fronts = extract_fronts(model, fan_out=1)
    assert len(fronts) == 1 and len(fronts[0]) >= 1

    candidates = enumerate_candidates(
        fronts, strategy="rank_align", max_candidates=None
    )
    assert candidates
    allowed = set(defaults.unary_operators)
    for cand in candidates:
        for pick in cand.picks:
            slang = sympy_to_slang(pick.sympy_expr, allowed_funcs=allowed)
            assert isinstance(slang, str) and slang
