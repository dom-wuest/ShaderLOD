"""The compare-view plot registry — edit this list to add/remove compare tabs."""

from __future__ import annotations

from plots.compare import make_compare_eval_figure, make_compare_pareto_figure

from .spec import ComparePlotSpec

COMPARE_PLOTS: list[ComparePlotSpec] = [
    ComparePlotSpec("compare-eval", "Evaluation", make_compare_eval_figure),
    ComparePlotSpec("compare-pareto", "Pareto", make_compare_pareto_figure),
]
