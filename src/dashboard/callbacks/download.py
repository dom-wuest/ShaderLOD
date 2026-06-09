"""Remote run/suite download callbacks (B2 sync orchestrator)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dash import ALL, Input, Output, State, ctx, html, no_update

from run_data import load_output_index
from run_data.index import _run_index_from_summary

from ..components.run_list import _build_run_sections
from ..components.tables import _run_row


def register(
    app,
    *,
    orchestrator: Any,
    output_dir: Path,
    max_runs: int | None,
) -> None:
    sync_available = orchestrator is not None

    @app.callback(
        Output("download-complete-store", "data"),
        Output("selected-run-store", "data", allow_duplicate=True),
        Output("download-status-msg", "children"),
        Input("download-run-btn", "n_clicks"),
        State("selected-run-store", "data"),
        State("download-complete-store", "data"),
        prevent_initial_call=True,
    )
    def download_remote_run(n_clicks, run_path, current_counter):
        if not n_clicks or not run_path:
            return no_update, no_update, no_update
        if orchestrator is None:
            return no_update, no_update, "Sync not configured."
        run_id = Path(run_path).name
        print(f"[download] Downloading run '{run_id}' …")
        try:
            orchestrator.ensure_run_local(run_id)
        except Exception as exc:
            print(f"[download] ✗ Failed: {exc}")
            return no_update, no_update, f"Download failed: {exc}"
        print(f"[download] ✓ Done: {run_id}")
        # Increment counter to trigger re-render, re-set run_path to re-trigger detail.
        return (current_counter or 0) + 1, run_path, ""

    @app.callback(
        Output({"type": "run-index-table", "suite": ALL}, "data", allow_duplicate=True),
        Input("download-complete-store", "data"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State("selected-run-store", "data"),
        prevent_initial_call=True,
    )
    def refresh_run_table_after_download(counter, all_rows, run_path):
        if not counter or not run_path:
            return [no_update] * len(all_rows)
        run_dir = Path(run_path)
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            return [no_update] * len(all_rows)
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            new_run_index = _run_index_from_summary(run_dir, summary)
            new_row = _run_row(new_run_index)
        except Exception:
            return [no_update] * len(all_rows)
        updated = []
        for rows in all_rows:
            updated.append(
                [new_row if row.get("run_path") == run_path else row for row in rows]
            )
        return updated

    @app.callback(
        Output("run-index-view", "children"),
        Input({"type": "download-suite-btn", "suite": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def download_suite_runs(_all_clicks):
        triggered = ctx.triggered_id
        if (
            not isinstance(triggered, dict)
            or triggered.get("type") != "download-suite-btn"
        ):
            return no_update
        if orchestrator is None:
            print("[download] Suite download requested but sync is not configured.")
            return no_update
        suite_id = triggered["suite"]
        fresh_index = load_output_index(
            output_dir, orchestrator=orchestrator, max_runs=max_runs
        )
        remote_run_ids = [
            r.run_id
            for r in fresh_index.runs
            if r.suite_id == suite_id and not r.is_local
        ]
        if not remote_run_ids:
            print(f"[download] Suite '{suite_id}': no remote runs to download.")
            return no_update
        print(
            f"[download] Suite '{suite_id}': downloading {len(remote_run_ids)} run(s) …"
        )
        for run_id in remote_run_ids:
            print(f"[download]   → {run_id}")
            try:
                orchestrator.ensure_run_local(run_id)
                print(f"[download]   ✓ {run_id}")
            except Exception as exc:
                print(f"[download]   ✗ {run_id}: {exc}")
        print(f"[download] Suite '{suite_id}': done. Rebuilding run list …")
        fresh_index = load_output_index(
            output_dir, orchestrator=orchestrator, max_runs=max_runs
        )
        return [
            html.Div(
                _build_run_sections(fresh_index, sync_available=sync_available),
                style={"padding": "16px 20px"},
            )
        ]
