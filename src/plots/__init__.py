"""Pure plotly figure builders for run inspection and comparison.

Each builder takes data (a :class:`run_data.RunData` or a list of them) plus an
optional selection and returns a ``plotly.graph_objects.Figure``. No ``dash``
import lives here, so these are reusable from notebooks and tests.
"""

from __future__ import annotations

from .compare import make_compare_eval_figure, make_compare_pareto_figure
from .duration import (
    cpu_profile_level,
    make_duration_breakdown_figure,
    make_training_cpu_breakdown_figure,
)
from .evaluation import make_eval_figure
from .frame_timeline import make_frame_timeline_figure
from .objective_score import make_objective_figure
from .pareto import make_pareto_figure
from .perf_histogram import make_perf_histogram
from .style import placeholder_figure
from .training import make_training_figure

__all__ = [
    "make_eval_figure",
    "make_training_figure",
    "make_pareto_figure",
    "make_objective_figure",
    "make_duration_breakdown_figure",
    "make_training_cpu_breakdown_figure",
    "cpu_profile_level",
    "make_perf_histogram",
    "make_frame_timeline_figure",
    "make_compare_eval_figure",
    "make_compare_pareto_figure",
    "placeholder_figure",
]
