"""Plot registries for the inspector and compare views."""

from .compare import COMPARE_PLOTS
from .inspector import (
    INSPECTOR_PLOTS,
    flatten_inspector_graphs,
    spec_by_id,
    tab_graph_ids,
)
from .spec import ComparePlotSpec, PlotSpec, SubPlotSpec

__all__ = [
    "INSPECTOR_PLOTS",
    "COMPARE_PLOTS",
    "PlotSpec",
    "SubPlotSpec",
    "ComparePlotSpec",
    "flatten_inspector_graphs",
    "spec_by_id",
    "tab_graph_ids",
]
