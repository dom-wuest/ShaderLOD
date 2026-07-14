"""Registry dataclasses describing inspector and compare plots.

Adding a plot to the inspector is: write a builder in ``src/plots/`` and append
one :class:`PlotSpec` to ``registry.inspector.INSPECTOR_PLOTS``. No layout or
callback edits are needed — the layout iterates the registry and a single
pattern-matching callback renders every plot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import plotly.graph_objects as go

from run_data import RunData


@dataclass(frozen=True)
class SubPlotSpec:
    """An extra figure rendered inside a parent plot's tab (e.g. fine breakdowns)."""

    id: str
    build: Callable[[RunData, str | None], go.Figure]
    applies_to: Callable[[RunData], bool] = lambda run: True
    graph_style: dict | None = None


@dataclass(frozen=True)
class PlotSpec:
    """One inspector tab: a builder + visibility predicate + render options."""

    id: str
    label: str
    build: Callable[[RunData, str | None], go.Figure]
    applies_to: Callable[[RunData], bool] = lambda run: True
    # False => only built when the run opens, never re-built on trial selection.
    reacts_to_selection: bool = True
    # True => never built on run-open; built only when its tab is selected. Use
    # for W&B-backed plots whose data is slow to fetch (loss history, duration).
    lazy: bool = False
    graph_config: dict = field(default_factory=lambda: {"displayModeBar": True})
    graph_style: dict | None = None
    subplots: tuple[SubPlotSpec, ...] = ()


@dataclass(frozen=True)
class ComparePlotSpec:
    """One compare-view tab: a builder over runs + per-run trial picks + highlight idx."""

    id: str
    label: str
    build: Callable[[list[RunData], dict | None, int | None], go.Figure]
    applies_to: Callable[[list[RunData]], bool] = lambda runs: True
