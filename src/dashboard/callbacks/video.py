"""Trajectory-video rendering: launch a subprocess, poll, and serve the result."""

from __future__ import annotations

import atexit
import shutil
import subprocess
import tempfile
from pathlib import Path

from dash import Input, Output, State, dcc, html, no_update
from flask import send_from_directory

from ..state import get_run
from ..theme import C_ACCENT, C_BORDER_LIGHT, C_TEXT_MUTED

# Repo root: src/dashboard/callbacks/video.py → parents[3].
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Temp dir for rendered videos — cleaned up automatically on process exit.
_temp_video_dir: Path = Path(tempfile.mkdtemp(prefix="dash_video_"))
atexit.register(shutil.rmtree, str(_temp_video_dir), ignore_errors=True)

# Running render subprocesses keyed by "run_path::trial_id".
_render_procs: dict[str, subprocess.Popen] = {}


def _video_key(run_path: str, trial_id: str | None) -> str:
    return f"{Path(run_path).name}__{trial_id or 'best'}"


def _video_path(run_path: str, trial_id: str | None) -> Path:
    return _temp_video_dir / f"{_video_key(run_path, trial_id)}.mp4"


def _resolve_video_trial_id(run_path: str, selected_row: int | None) -> str | None:
    if selected_row is None:
        return None
    try:
        run = get_run(run_path)
        if 0 <= selected_row < len(run.trials):
            return run.trials[selected_row].trial_id
    except Exception:
        pass
    return None


def register(app) -> None:
    @app.server.route("/video/<filename>")
    def serve_video(filename):
        return send_from_directory(str(_temp_video_dir), filename)

    @app.callback(
        Output("video-render-store", "data"),
        Output("render-video-btn", "disabled"),
        Output("video-poll-interval", "disabled"),
        Input("selected-run-store", "data"),
        Input("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def reset_video_on_selection_change(run_path, selected_row):
        """Reset video section whenever the run or trial selection changes."""
        if not run_path or not (Path(run_path) / "summary.json").exists():
            return (
                {
                    "status": "idle",
                    "run_path": None,
                    "trial_id": None,
                    "video_path": None,
                },
                False,
                True,
            )
        trial_id = _resolve_video_trial_id(run_path, selected_row)
        vpath = _video_path(run_path, trial_id)
        if vpath.exists():
            store = {
                "status": "done",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": str(vpath),
            }
            return store, False, True
        return (
            {
                "status": "idle",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": None,
            },
            False,
            True,
        )

    @app.callback(
        Output("video-render-store", "data", allow_duplicate=True),
        Output("render-video-btn", "disabled", allow_duplicate=True),
        Output("video-poll-interval", "disabled", allow_duplicate=True),
        Input("render-video-btn", "n_clicks"),
        State("video-render-store", "data"),
        prevent_initial_call=True,
    )
    def start_video_render(n_clicks, store):
        """Launch a render subprocess when the Render button is clicked."""
        if not n_clicks:
            return no_update, no_update, no_update
        run_path = (store or {}).get("run_path")
        if not run_path:
            return no_update, no_update, no_update
        trial_id = (store or {}).get("trial_id")
        vpath = _video_path(run_path, trial_id)
        proc_key = f"{run_path}::{trial_id}"

        # Don't re-launch if already running.
        existing = _render_procs.get(proc_key)
        if existing is not None and existing.poll() is None:
            new_store = {
                "status": "rendering",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": str(vpath),
            }
            return new_store, True, False

        cmd = [
            "uv",
            "run",
            "tools/render_video.py",
            run_path,
            "--output",
            str(vpath),
        ]
        if trial_id is not None:
            cmd += ["--trial-id", trial_id]
        print(f"[video] Launching render: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT))
        _render_procs[proc_key] = proc

        new_store = {
            "status": "rendering",
            "run_path": run_path,
            "trial_id": trial_id,
            "video_path": str(vpath),
        }
        return new_store, True, False

    @app.callback(
        Output("video-render-store", "data", allow_duplicate=True),
        Output("render-video-btn", "disabled", allow_duplicate=True),
        Output("video-poll-interval", "disabled", allow_duplicate=True),
        Input("video-poll-interval", "n_intervals"),
        State("video-render-store", "data"),
        prevent_initial_call=True,
    )
    def poll_video_render(n_intervals, store):
        """Check if the render subprocess has finished."""
        if (store or {}).get("status") != "rendering":
            return no_update, True, True
        run_path = store.get("run_path")
        trial_id = store.get("trial_id")
        proc_key = f"{run_path}::{trial_id}"
        proc = _render_procs.get(proc_key)
        if proc is None:
            return {**store, "status": "error"}, False, True
        ret = proc.poll()
        if ret is None:
            return no_update, no_update, no_update  # still running
        if ret == 0:
            print(f"[video] Render complete: {store.get('video_path')}")
            return {**store, "status": "done"}, False, True
        print(f"[video] Render failed (exit {ret})")
        return {**store, "status": "error"}, False, True

    @app.callback(
        Output("video-section-content", "children"),
        Input("video-render-store", "data"),
    )
    def update_video_section(store):
        """Update the video section content based on render state."""
        store = store or {}
        status = store.get("status", "idle")

        if status == "rendering":
            return [
                html.Div(
                    [
                        dcc.Loading(
                            html.Div(style={"width": "30px", "height": "30px"}),
                            type="circle",
                            color=C_ACCENT,
                        ),
                        html.Span(
                            "Rendering…",
                            style={
                                "fontSize": "12px",
                                "color": C_TEXT_MUTED,
                                "marginLeft": "10px",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "alignItems": "center",
                        "marginTop": "10px",
                    },
                )
            ]

        if status == "done":
            vpath = store.get("video_path")
            if vpath and Path(vpath).exists():
                return [
                    html.Video(
                        src=f"/video/{Path(vpath).name}",
                        controls=True,
                        autoPlay=False,
                        style={
                            "width": "100%",
                            "borderRadius": "6px",
                            "border": f"1px solid {C_BORDER_LIGHT}",
                            "marginTop": "10px",
                            "display": "block",
                            "maxHeight": "480px",
                        },
                    )
                ]

        if status == "error":
            return [
                html.Div(
                    "Render failed — check the terminal for details.",
                    style={"color": "#b42318", "fontSize": "12px", "marginTop": "8px"},
                )
            ]

        return []  # idle: nothing below the button
