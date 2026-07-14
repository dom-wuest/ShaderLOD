"""Inspector (detail view) callbacks: chrome, registry-driven plots, selection."""

from __future__ import annotations

from pathlib import Path

from dash import ALL, Input, Output, State, ctx, html, no_update

from plots import placeholder_figure
from plots.perf_histogram import make_perf_histogram

from ..components.config_panel import (
    _config_sections,
    _header_actions_children,
    _overview_panel_children,
    _remote_header_actions,
)
from ..components.formatting import _backend_badge, _remote_badge
from ..components.image_panel import _ERROR_MODE_LABELS, _image_comparison_children
from ..components.run_list import _remote_run_placeholder
from ..components.tables import _build_table, _styles_with_selection
from ..registry import flatten_inspector_graphs, tab_graph_ids
from ..state import get_run
from ..theme import (
    _BACK_HIDDEN,
    _BACK_VISIBLE,
    _HDR_LIST_HIDE,
    _HDR_LIST_SHOW,
    _HDR_RUN_HIDE,
    _HDR_RUN_SHOW,
)


def _is_local(run_path: str | None) -> bool:
    return bool(run_path) and (Path(run_path) / "summary.json").exists()


def _resolve_display_trial(run, selected_row):
    """Selected trial if any, else the run's best (fallback first) trial."""
    if selected_row is not None and 0 <= selected_row < len(run.trials):
        return run.trials[selected_row], run.trials[selected_row].trial_id
    best = next((t for t in run.trials if t.trial_id == run.best_trial_id), None)
    if best is None and run.trials:
        best = run.trials[0]
    return best, None


def register(app, *, sync_available: bool) -> None:
    # ── Chrome: everything except the registry plot figures ──────────────────
    @app.callback(
        Output("run-index-view", "style"),
        Output("run-detail-view", "style"),
        Output("back-btn", "style"),
        Output("header-list-info", "style"),
        Output("header-run-info", "style"),
        Output("header-run-info", "children"),
        Output("header-actions", "children"),
        Output("detail-overview-panel", "children"),
        Output("detail-config-panel", "children"),
        Output("detail-trial-table", "columns"),
        Output("detail-trial-table", "data"),
        Output("detail-trial-table", "style_data_conditional"),
        Output("detail-image-comparison", "children"),
        Output("detail-perf-histogram", "figure"),
        Output({"type": "detail-plot-tab", "id": ALL}, "style"),
        Input("selected-run-store", "data"),
        State({"type": "detail-plot-tab", "id": ALL}, "id"),
    )
    def render_detail_chrome(run_path, tab_ids):
        visibility = {e.id: e.applies_to for e in flatten_inspector_graphs()}

        def _hidden_tabs():
            return [{"display": "none"} for _ in tab_ids]

        # No run selected → list view.
        if not run_path:
            return (
                {"display": "block"},
                {"display": "none"},
                _BACK_HIDDEN,
                _HDR_LIST_SHOW,
                _HDR_RUN_HIDE,
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                _image_comparison_children(None),
                placeholder_figure("Select a run to inspect it here"),
                _hidden_tabs(),
            )

        run_id = Path(run_path).name

        # Remote-only run — summary.json not present locally yet.
        if not _is_local(run_path):
            return (
                {"display": "none"},
                {"display": "block"},
                _BACK_VISIBLE,
                _HDR_LIST_HIDE,
                _HDR_RUN_SHOW,
                [
                    html.Span(run_id, style={"fontWeight": "800", "fontSize": "15px"}),
                    _remote_badge(),
                ],
                _remote_header_actions(sync_available=sync_available),
                [
                    html.Div(
                        _remote_run_placeholder(
                            run_path, sync_available=sync_available
                        ),
                        style={"padding": "16px"},
                    )
                ],
                [],
                [],
                [],
                [],
                _image_comparison_children(None),
                placeholder_figure("Download run to inspect it"),
                _hidden_tabs(),
            )

        run = get_run(run_path)
        columns, rows, base_styles = _build_table(run)
        styles = _styles_with_selection(base_styles, None)
        display_trial, _ = _resolve_display_trial(run, None)

        tab_styles = [
            {} if visibility.get(t["id"], lambda _r: True)(run) else {"display": "none"}
            for t in tab_ids
        ]

        return (
            {"display": "none"},
            {"display": "block"},
            _BACK_VISIBLE,
            _HDR_LIST_HIDE,
            _HDR_RUN_SHOW,
            [
                html.Span(run.run_id, style={"fontWeight": "800", "fontSize": "15px"}),
                _backend_badge(run.backend),
            ],
            _header_actions_children(run),
            _overview_panel_children(run),
            _config_sections(run),
            columns,
            rows,
            styles,
            _image_comparison_children(display_trial),
            make_perf_histogram(run, run.best_trial_id),
            tab_styles,
        )

    # ── Registry-driven plot figures (run open, trial selection, or tab open) ─
    @app.callback(
        Output({"type": "detail-plot", "id": ALL}, "figure"),
        Input("detail-selection-store", "data"),
        Input("selected-run-store", "data"),
        Input("download-complete-store", "data"),
        Input("detail-plot-tabs", "value"),
        State({"type": "detail-plot", "id": ALL}, "id"),
        prevent_initial_call=True,
    )
    def render_detail_plots(selected_row, run_path, _dl, active_tab, graph_ids):
        if not _is_local(run_path):
            return [
                placeholder_figure("Select a run to inspect it here") for _ in graph_ids
            ]

        run = get_run(run_path)
        _, selected_id = _resolve_display_trial(run, selected_row)
        is_selection_trigger = ctx.triggered_id == "detail-selection-store"
        is_tab_trigger = ctx.triggered_id == "detail-plot-tabs"

        # Graphs belonging to the currently-open tab (tab + its subplots). Lazy
        # (W&B-backed) plots are built only while their tab is active; switching
        # tabs rebuilds just the newly-opened tab, not the eager plots.
        active_ids = set(
            tab_graph_ids().get(active_tab, [active_tab] if active_tab else [])
        )

        entries = {e.id: e for e in flatten_inspector_graphs()}
        out = []
        for gid in graph_ids:  # iterate in the order Dash provides — see plan
            entry = entries.get(gid["id"])
            if entry is None:
                out.append(no_update)
                continue
            in_active_tab = gid["id"] in active_ids
            if is_tab_trigger:
                # Tab switch: only (re)build the tab that was just opened.
                if not in_active_tab:
                    out.append(no_update)
                    continue
            elif entry.lazy and not in_active_tab:
                # Run-open / selection / download: skip lazy plots not on view.
                out.append(no_update)
                continue
            if not entry.applies_to(run):
                out.append(placeholder_figure(""))
            elif is_selection_trigger and not entry.reacts_to_selection:
                out.append(no_update)
            else:
                out.append(entry.build(run, selected_id))
        return out

    # ── Trial selection store ────────────────────────────────────────────────
    @app.callback(
        Output("detail-selection-store", "data"),
        # Reset clickData after a handled Pareto click so clicking the same point
        # again re-fires (Dash dedupes identical clickData).
        Output({"type": "detail-plot", "id": ALL}, "clickData"),
        Input("detail-trial-table", "active_cell"),
        Input("detail-clear-btn", "n_clicks"),
        Input("selected-run-store", "data"),
        Input({"type": "detail-plot", "id": ALL}, "clickData"),
        State({"type": "detail-plot", "id": ALL}, "id"),
        State("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def update_detail_selection(
        active_cell, _clear_clicks, selected_run, all_click_data, plot_ids, current_row
    ):
        keep_clicks = [no_update for _ in plot_ids]
        if not selected_run:
            return None, keep_clicks
        triggered = ctx.triggered_id
        if triggered in (None, "detail-clear-btn", "selected-run-store"):
            return None, keep_clicks
        # A click on the Pareto plot selects that trial (its row index).
        if (
            isinstance(triggered, dict)
            and triggered.get("type") == "detail-plot"
            and triggered.get("id") == "pareto"
        ):
            click_data = next(
                (
                    cd
                    for cd, pid in zip(all_click_data or [], plot_ids or [])
                    if pid.get("id") == "pareto"
                ),
                None,
            )
            points = (click_data or {}).get("points") or []
            custom = points[0].get("customdata") if points else None
            if not custom:
                return no_update, keep_clicks
            return custom[0], [None for _ in plot_ids]
        if active_cell is not None:
            return active_cell["row"], keep_clicks
        return current_row, keep_clicks

    # ── Selection extras: image panel, perf histogram, table highlight ───────
    @app.callback(
        Output("detail-image-comparison", "children", allow_duplicate=True),
        Output("detail-perf-histogram", "figure", allow_duplicate=True),
        Output("detail-trial-table", "style_data_conditional", allow_duplicate=True),
        Input("detail-selection-store", "data"),
        Input("selected-run-store", "data"),
        Input("download-complete-store", "data"),
        State("detail-error-mode-store", "data"),
        State("detail-show-stored-exr-store", "data"),
        prevent_initial_call=True,
    )
    def render_detail_selection_extras(
        selected_row, run_path, _dl, error_mode, show_stored_exr
    ):
        if not _is_local(run_path):
            return (
                _image_comparison_children(None),
                placeholder_figure("Select a run"),
                [],
            )
        run = get_run(run_path)
        display_trial, selected_id = _resolve_display_trial(run, selected_row)
        _, _, base_styles = _build_table(run)
        styles = _styles_with_selection(base_styles, selected_row)
        effective_mode = error_mode if error_mode in _ERROR_MODE_LABELS else None
        return (
            _image_comparison_children(
                display_trial,
                mode=effective_mode,
                show_stored_exr=bool(show_stored_exr),
            ),
            make_perf_histogram(run, selected_id or run.best_trial_id),
            styles,
        )

    # ── Error-map UI: keep store state synced with the radio/checkbox ────────
    @app.callback(
        Output("detail-error-mode-store", "data"),
        Input("detail-error-mode-radio", "value"),
        prevent_initial_call=True,
    )
    def update_detail_error_mode_store(value):
        if value not in _ERROR_MODE_LABELS:
            return no_update
        return value

    @app.callback(
        Output("detail-show-stored-exr-store", "data"),
        Input("detail-show-stored-exr", "value"),
        prevent_initial_call=True,
    )
    def update_detail_show_stored_exr_store(value):
        # Component is either a Checklist (value=list) or a hidden Div (no value).
        if not isinstance(value, list):
            return False
        return "on" in value

    @app.callback(
        Output("detail-image-comparison", "children", allow_duplicate=True),
        Input("detail-error-mode-store", "data"),
        Input("detail-show-stored-exr-store", "data"),
        State("selected-run-store", "data"),
        State("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def rerender_detail_image_comparison(mode, show_stored_exr, run_path, selected_row):
        if not _is_local(run_path):
            return no_update
        run = get_run(run_path)
        display_trial, _ = _resolve_display_trial(run, selected_row)
        effective_mode = mode if mode in _ERROR_MODE_LABELS else None
        return _image_comparison_children(
            display_trial, mode=effective_mode, show_stored_exr=bool(show_stored_exr)
        )
