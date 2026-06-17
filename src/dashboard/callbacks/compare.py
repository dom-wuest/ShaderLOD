"""Compare-view callbacks: build view, selection highlight, registry plots, images."""

from __future__ import annotations

from pathlib import Path

from dash import ALL, Input, Output, State, ctx, dcc, no_update

from ..components.compare_view import (
    _build_compare_view,
    _compare_error_block,
    _compare_image_grid,
    _compare_metric_grid_children,
    build_comparison_png,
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
        Output("compare-trial-selection-store", "data"),
        # Reset clickData after each handled click so clicking the *same* point
        # again re-fires (Dash dedupes identical clickData, which would otherwise
        # break click-to-toggle-off).
        Output({"type": "compare-plot", "id": ALL}, "clickData"),
        # Wildcard Input so the callback survives the compare-plot graphs not
        # existing at app load (they are built only when the compare view opens).
        Input({"type": "compare-plot", "id": ALL}, "clickData"),
        Input({"type": "compare-clear-btn", "idx": ALL}, "n_clicks"),
        Input("view-mode-store", "data"),
        Input("selected-runs-store", "data"),
        State({"type": "compare-plot", "id": ALL}, "id"),
        State("compare-trial-selection-store", "data"),
        prevent_initial_call=True,
    )
    def update_compare_trial_selection(
        all_click_data, clear_clicks, _mode, _selected_runs, plot_ids, current
    ):
        keep_clicks = [no_update for _ in plot_ids]
        triggered = ctx.triggered_id
        # Reset whenever we (re)enter compare mode or the run set changes.
        if triggered in ("view-mode-store", "selected-runs-store"):
            return {}, keep_clicks
        if isinstance(triggered, dict) and triggered.get("type") == "compare-clear-btn":
            if not clear_clicks or not any(c for c in clear_clicks if c):
                return no_update, keep_clicks
            return {}, keep_clicks
        # Only the Pareto plot drives trial selection.
        if not (
            isinstance(triggered, dict)
            and triggered.get("type") == "compare-plot"
            and triggered.get("id") == "compare-pareto"
        ):
            return no_update, keep_clicks
        click_data = next(
            (
                cd
                for cd, pid in zip(all_click_data or [], plot_ids or [])
                if pid.get("id") == "compare-pareto"
            ),
            None,
        )
        points = (click_data or {}).get("points") or []
        custom = points[0].get("customdata") if points else None
        if not custom or len(custom) < 2:
            return no_update, keep_clicks
        run_idx, trial_id = str(custom[0]), custom[1]
        selection = dict(current or {})
        if selection.get(run_idx) == trial_id:
            selection.pop(run_idx, None)  # toggle off → revert to best trial
        else:
            selection[run_idx] = trial_id
        # Clear clickData on every graph so the next click (even on the same
        # point) is seen as a change.
        return selection, [None for _ in plot_ids]

    @app.callback(
        Output("compare-names-store", "data"),
        Input({"type": "compare-name-input", "col": ALL}, "value"),
        Input("view-mode-store", "data"),
        Input("selected-runs-store", "data"),
        State({"type": "compare-name-input", "col": ALL}, "id"),
        prevent_initial_call=True,
    )
    def update_compare_names(values, _mode, _selected_runs, ids):
        triggered = ctx.triggered_id
        # Reset edited labels whenever we (re)enter compare or the run set changes.
        if triggered in ("view-mode-store", "selected-runs-store"):
            return {}
        names: dict[str, str] = {}
        for val, cid in zip(values or [], ids or []):
            if val is not None and str(val).strip() != "":
                names[str(cid["col"])] = str(val)
        return names

    @app.callback(
        Output("compare-image-grid", "children"),
        Input("compare-error-mode-store", "data"),
        Input("compare-trial-selection-store", "data"),
        Input("compare-names-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        prevent_initial_call=True,
    )
    def rerender_compare_image_grid(mode, selected_trials, names, run_paths, view_mode):
        if view_mode != "compare" or not run_paths or len(run_paths) < 2:
            return no_update
        runs = _local_runs(run_paths)
        if len(runs) < 2:
            return no_update
        effective_mode = mode if mode in _ERROR_MODE_LABELS else "flip"
        return _compare_image_grid(
            runs, mode=effective_mode, selected_trials=selected_trials, names=names
        )

    @app.callback(
        Output("compare-export-download", "data"),
        Input("compare-export-btn", "n_clicks"),
        State("compare-error-mode-store", "data"),
        State("compare-trial-selection-store", "data"),
        State("compare-names-store", "data"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def export_comparison(n_clicks, mode, selected_trials, names, run_paths):
        if not n_clicks or not run_paths or len(run_paths) < 2:
            return no_update
        runs = _local_runs(run_paths)
        if len(runs) < 2:
            return no_update
        effective_mode = mode if mode in _ERROR_MODE_LABELS else "flip"
        png = build_comparison_png(
            runs,
            mode=effective_mode,
            selected_trials=selected_trials,
            names=names,
        )
        if png is None:
            return no_update
        import datetime

        r0 = runs[0]
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"compare_{r0.shader_id}_{r0.target_function}_{stamp}.png"
        return dcc.send_bytes(lambda buf: buf.write(png), fname)

    @app.callback(
        Output({"type": "compare-plot", "id": ALL}, "figure"),
        Output("compare-metric-grid", "children"),
        Input("compare-selection-store", "data"),
        Input("compare-trial-selection-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        State({"type": "compare-plot", "id": ALL}, "id"),
        prevent_initial_call=True,
    )
    def render_compare_selection(
        selected_idx, selected_trials, run_paths, mode, plot_ids
    ):
        if mode != "compare" or not run_paths or len(run_paths) < 2:
            return [no_update for _ in plot_ids], no_update
        runs = _local_runs(run_paths)
        if len(runs) < 2:
            return [no_update for _ in plot_ids], no_update
        builders = {spec.id: spec.build for spec in COMPARE_PLOTS}
        figures = [
            builders[pid["id"]](runs, selected_trials, selected_idx)
            if pid["id"] in builders
            else no_update
            for pid in plot_ids
        ]
        return figures, _compare_metric_grid_children(
            runs, selected_idx, selected_trials
        )
