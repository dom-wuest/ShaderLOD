"""View routing, multi-select aggregation, table sorting, open-folder."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from dash import ALL, Input, Output, State, ctx, html, no_update

from ..components.tables import _sort_rows
from ..theme import (
    _BACK_HIDDEN,
    _BACK_VISIBLE,
    _HDR_LIST_HIDE,
    _HDR_LIST_SHOW,
    _HDR_RUN_HIDE,
    _HDR_RUN_SHOW,
)


def _open_run_folder(run_dir: Path) -> None:
    folder = str(run_dir.resolve())
    if sys.platform.startswith("win") and hasattr(os, "startfile"):
        os.startfile(folder)  # type: ignore[attr-defined]
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", folder])
        return
    subprocess.Popen(["xdg-open", folder])


def register(app) -> None:
    @app.callback(
        Output("detail-action-store", "data"),
        Input("open-folder-btn", "n_clicks"),
        State("selected-run-store", "data"),
        prevent_initial_call=True,
    )
    def open_selected_run_folder(_clicks, run_path):
        if not _clicks or not run_path:
            return None
        try:
            _open_run_folder(Path(run_path))
            print(f"[dashboard] Opening folder: {run_path}")
        except Exception as exc:  # pragma: no cover
            return {"status": "error", "message": str(exc)}
        return {"status": "opened", "path": run_path}

    @app.callback(
        Output("selected-run-store", "data"),
        Output("view-mode-store", "data"),
        Output({"type": "run-index-table", "suite": ALL}, "active_cell"),
        Input("back-btn", "n_clicks"),
        Input("compare-btn", "n_clicks"),
        Input({"type": "run-index-table", "suite": ALL}, "active_cell"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "id"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def view_mode_controller(
        _back_clicks, _compare_clicks, active_cells, all_data, table_ids, selected_runs
    ):
        triggered = ctx.triggered_id
        n = len(table_ids)
        noop_cells = [no_update] * n
        if triggered == "back-btn":
            return None, "list", [None] * n
        if triggered == "compare-btn":
            if not selected_runs or len(selected_runs) < 2:
                return no_update, no_update, noop_cells
            return no_update, "compare", noop_cells
        if isinstance(triggered, dict) and triggered.get("type") == "run-index-table":
            for idx, table_id in enumerate(table_ids):
                if table_id != triggered:
                    continue
                active_cell = active_cells[idx]
                if active_cell is None:
                    return no_update, no_update, noop_cells
                # The copy-id column is handled by a clientside clipboard callback.
                # A click there must not navigate; and we must NOT clear active_cell
                # here — this callback outputs active_cell, so it runs before the
                # clientside one, and clearing it would make the clientside read a
                # null cell. Leaving it set lets the clientside read the run-id.
                if active_cell.get("column_id") == "copy_id":
                    return no_update, no_update, noop_cells
                # Clear this table's active_cell so re-clicking the same row re-fires.
                cleared = list(noop_cells)
                cleared[idx] = None
                return all_data[idx][active_cell["row"]]["run_path"], "detail", cleared
        return no_update, no_update, noop_cells

    @app.callback(
        Output("selected-runs-store", "data"),
        Input({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        prevent_initial_call=True,
    )
    def aggregate_selected_runs(all_selected_rows, all_data):
        paths: list[str] = []
        for sel, rows in zip(all_selected_rows or [], all_data or [], strict=False):
            for row_idx in sel or []:
                if 0 <= row_idx < len(rows):
                    paths.append(rows[row_idx]["run_path"])
        return paths

    @app.callback(
        Output("compare-btn", "disabled"),
        Output("compare-btn", "children"),
        Output("compare-btn", "title"),
        Input("selected-runs-store", "data"),
    )
    def update_compare_btn(selected_runs):
        n = len(selected_runs or [])
        if n >= 2:
            return False, f"Compare ({n})", f"Compare {n} selected runs"
        return (
            True,
            "Compare" if n == 0 else f"Compare ({n})",
            "Select 2+ runs to enable",
        )

    @app.callback(
        Output("run-index-view", "style", allow_duplicate=True),
        Output("run-detail-view", "style", allow_duplicate=True),
        Output("run-compare-view", "style"),
        Output("back-btn", "style", allow_duplicate=True),
        Output("header-list-info", "style", allow_duplicate=True),
        Output("header-run-info", "style", allow_duplicate=True),
        Output("header-run-info", "children", allow_duplicate=True),
        Output("header-actions", "children", allow_duplicate=True),
        Input("view-mode-store", "data"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def route_view(mode, selected_runs):
        if mode == "compare":
            n = len(selected_runs or [])
            return (
                {"display": "none"},
                {"display": "none"},
                {"display": "block"},
                _BACK_VISIBLE,
                _HDR_LIST_HIDE,
                _HDR_RUN_SHOW,
                [
                    html.Span(
                        f"Comparing {n} runs",
                        style={"fontWeight": "800", "fontSize": "15px"},
                    )
                ],
                [],
            )
        if mode == "list":
            return (
                {"display": "block"},
                {"display": "none"},
                {"display": "none"},
                _BACK_HIDDEN,
                _HDR_LIST_SHOW,
                _HDR_RUN_HIDE,
                [],
                [],
            )
        # "detail" — render_detail_chrome already drives list/detail visibility
        # and header content. We only need to hide the compare view.
        return (
            no_update,
            no_update,
            {"display": "none"},
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
        )

    @app.callback(
        Output({"type": "run-index-table", "suite": ALL}, "data"),
        Output({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        Input({"type": "run-index-table", "suite": ALL}, "sort_by"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        prevent_initial_call=True,
    )
    def sort_run_tables(all_sort_by, all_rows, all_selected):
        new_rows: list[list[dict]] = []
        new_selected: list[list[int]] = []
        for rows, sort_by, selected in zip(
            all_rows, all_sort_by, all_selected or [], strict=False
        ):
            sorted_rows = _sort_rows(rows, sort_by)
            selected_paths = {
                rows[i]["run_path"] for i in (selected or []) if 0 <= i < len(rows)
            }
            new_sel = [
                i
                for i, r in enumerate(sorted_rows)
                if r.get("run_path") in selected_paths
            ]
            new_rows.append(sorted_rows)
            new_selected.append(new_sel)
        return new_rows, new_selected

    # Copy the clicked row's run-id to the clipboard (clientside so it can use
    # the browser clipboard API). The navigation callback above suppresses the
    # run-open that a copy-cell click would otherwise trigger.
    app.clientside_callback(
        """
        function(activeCells, allData, ids) {
            const ctx = window.dash_clientside.callback_context;
            const noUpdate = window.dash_clientside.no_update;
            if (!ctx.triggered || !ctx.triggered.length) return noUpdate;
            const propId = ctx.triggered[0].prop_id;
            const idStr = propId.substring(0, propId.lastIndexOf('.'));
            let triggeredId;
            try { triggeredId = JSON.parse(idStr); } catch (e) { return noUpdate; }
            let idx = -1;
            for (let i = 0; i < ids.length; i++) {
                if (ids[i].type === triggeredId.type &&
                    ids[i].suite === triggeredId.suite) { idx = i; break; }
            }
            if (idx < 0) return noUpdate;
            const cell = activeCells[idx];
            if (!cell || cell.column_id !== 'copy_id') return noUpdate;
            const row = (allData[idx] || [])[cell.row] || {};
            const runId = row.run_id;
            if (!runId) return noUpdate;
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(runId);
            }
            return 'Copied ' + runId + ' \\u2713';
        }
        """,
        Output("copy-id-toast", "children"),
        Input({"type": "run-index-table", "suite": ALL}, "active_cell"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "id"),
        prevent_initial_call=True,
    )
