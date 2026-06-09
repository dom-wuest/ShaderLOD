"""Compare-view callbacks: build view, selection highlight, registry plots, images."""

from __future__ import annotations

from pathlib import Path

from dash import ALL, Input, Output, State, ctx, no_update

from ..components.compare_view import (
    _build_compare_view,
    _compare_error_block,
    _compare_image_grid,
    _compare_metric_grid_children,
)
from ..components.image_panel import _ERROR_MODE_LABELS
from ..registry import COMPARE_PLOTS
from ..state import get_run


def _local_runs(run_paths):
    return [
        get_run(p) for p in (run_paths or []) if (Path(p) / "summary.json").exists()
    ]


def register(app) -> None:
    @app.callback(
        Output("run-compare-view", "children"),
        Input("view-mode-store", "data"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def render_compare_view(mode, selected_runs):
        if mode != "compare":
            return no_update
        if not selected_runs or len(selected_runs) < 2:
            return [_compare_error_block("Select at least two runs to compare.")]
        return _build_compare_view(list(selected_runs))

    @app.callback(
        Output("compare-selection-store", "data"),
        Input({"type": "compare-run-cell", "idx": ALL, "metric": ALL}, "n_clicks"),
        Input({"type": "compare-clear-btn", "idx": ALL}, "n_clicks"),
        Input("view-mode-store", "data"),
        Input("selected-runs-store", "data"),
        State("compare-selection-store", "data"),
        prevent_initial_call=True,
    )
    def update_compare_selection(
        cell_clicks, clear_clicks, mode, _selected_runs, current
    ):
        triggered = ctx.triggered_id
        # Reset selection whenever we (re)enter compare mode or the run set changes.
        if triggered in ("view-mode-store", "selected-runs-store"):
            return None
        if isinstance(triggered, dict) and triggered.get("type") == "compare-clear-btn":
            if not clear_clicks or not any(c for c in clear_clicks if c):
                return no_update
            return None
        if isinstance(triggered, dict) and triggered.get("type") == "compare-run-cell":
            if not cell_clicks or not any(c for c in cell_clicks if c):
                return no_update
            idx = triggered.get("idx")
            if current == idx:
                return None
            return idx
        return no_update

    @app.callback(
        Output("compare-error-mode-store", "data"),
        Input("compare-error-mode-radio", "value"),
        prevent_initial_call=True,
    )
    def update_compare_error_mode_store(value):
        if value not in _ERROR_MODE_LABELS:
            return no_update
        return value

    @app.callback(
        Output("compare-image-grid", "children"),
        Input("compare-error-mode-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        prevent_initial_call=True,
    )
    def rerender_compare_image_grid(mode, run_paths, view_mode):
        if view_mode != "compare" or not run_paths or len(run_paths) < 2:
            return no_update
        runs = _local_runs(run_paths)
        if len(runs) < 2:
            return no_update
        effective_mode = mode if mode in _ERROR_MODE_LABELS else "flip"
        return _compare_image_grid(runs, mode=effective_mode)

    @app.callback(
        Output({"type": "compare-plot", "id": ALL}, "figure"),
        Output("compare-metric-grid", "children"),
        Input("compare-selection-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        State({"type": "compare-plot", "id": ALL}, "id"),
        prevent_initial_call=True,
    )
    def render_compare_selection(selected_idx, run_paths, mode, plot_ids):
        if mode != "compare" or not run_paths or len(run_paths) < 2:
            return [no_update for _ in plot_ids], no_update
        runs = _local_runs(run_paths)
        if len(runs) < 2:
            return [no_update for _ in plot_ids], no_update
        builders = {spec.id: spec.build for spec in COMPARE_PLOTS}
        figures = [
            builders[pid["id"]](runs, selected_idx)
            if pid["id"] in builders
            else no_update
            for pid in plot_ids
        ]
        return figures, _compare_metric_grid_children(runs, selected_idx)
