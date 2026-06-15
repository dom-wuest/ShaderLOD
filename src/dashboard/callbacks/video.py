"""Trajectory-video rendering: launch a subprocess, poll, and serve the result."""

from __future__ import annotations

import atexit
import shutil
import subprocess
import tempfile
from pathlib import Path

from dash import Input, Output, State, dcc, html, no_update
from flask import send_from_directory

from ..components.image_panel import _default_error_mode_for_trial
from ..state import get_run
from ..theme import C_ACCENT, C_BORDER_LIGHT, C_TEXT_MUTED

# Repo root: src/dashboard/callbacks/video.py → parents[3].
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Temp dir for rendered videos — cleaned up automatically on process exit.
_temp_video_dir: Path = Path(tempfile.mkdtemp(prefix="dash_video_"))
atexit.register(shutil.rmtree, str(_temp_video_dir), ignore_errors=True)

# Running render subprocesses keyed by "run_path::trial_id::error_mode".
_render_procs: dict[str, subprocess.Popen] = {}

# Image-panel error-mode keys → the renderer's ErrorMode values.
_MODE_KEY_TO_RENDERER: dict[str, str] = {
    "abs": "absolute",
    "sqr": "squared",
    "flip": "flip",
}

_LUT_MISSING_MESSAGE = (
    "LUT data (lut.npz) is not available for this trial, so the video can't be "
    "rendered. It was most likely excluded from the cloud upload because it "
    "exceeded the size cap, and therefore wasn't downloaded with the run."
)


def _video_key(run_path: str, trial_id: str | None, error_mode: str) -> str:
    return f"{Path(run_path).name}__{trial_id or 'best'}__{error_mode}"


def _video_path(run_path: str, trial_id: str | None, error_mode: str) -> Path:
    return _temp_video_dir / f"{_video_key(run_path, trial_id, error_mode)}.mp4"


def _find_trial(run, trial_id: str | None):
    if trial_id is None:
        return None
    for trial in run.trials:
        if trial.trial_id == trial_id:
            return trial
    return None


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


def _resolve_error_mode(mode_store: str | None, trial) -> str:
    """Map the image-panel selection to a renderer ErrorMode.

    ``mode_store`` is "auto" | "abs" | "sqr" | "flip" (the inspector store). For
    "auto" we fall back to the trial's natural default (FLIP for flip runs,
    squared otherwise), matching the image comparison panel.
    """
    key = mode_store or "auto"
    if key == "auto":
        key = _default_error_mode_for_trial(trial)
    return _MODE_KEY_TO_RENDERER.get(key, "squared")


def _lut_missing(run_path: str, trial_id: str | None) -> bool:
    """True for a LUT trial whose lut.npz is absent (e.g. oversized, not uploaded)."""
    try:
        run = get_run(run_path)
    except Exception:
        return False
    if (run.backend or "").lower() != "lut":
        return False
    trial = _find_trial(run, trial_id)
    trial_dir = trial.trial_dir if trial is not None else None
    if trial_dir is None:
        trial_dir = Path(run_path) / "sweep" / "trials" / (trial_id or "")
    return not (Path(trial_dir) / "lut.npz").is_file()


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
        Input("detail-error-mode-store", "data"),
        prevent_initial_call=True,
    )
    def reset_video_on_selection_change(run_path, selected_row, mode_store):
        """Reset video section whenever the run, trial, or error mode changes."""
        if not run_path or not (Path(run_path) / "summary.json").exists():
            return (
                {
                    "status": "idle",
                    "run_path": None,
                    "trial_id": None,
                    "error_mode": "squared",
                    "video_path": None,
                    "message": None,
                },
                False,
                True,
            )
        trial_id = _resolve_video_trial_id(run_path, selected_row)
        trial = _find_trial(get_run(run_path), trial_id)
        error_mode = _resolve_error_mode(mode_store, trial)

        # LUT trials without their lut.npz (e.g. oversized → not uploaded) can't
        # be rendered. Surface a clear message up-front and keep the button off.
        if _lut_missing(run_path, trial_id):
            return (
                {
                    "status": "unavailable",
                    "run_path": run_path,
                    "trial_id": trial_id,
                    "error_mode": error_mode,
                    "video_path": None,
                    "message": _LUT_MISSING_MESSAGE,
                },
                True,
                True,
            )

        vpath = _video_path(run_path, trial_id, error_mode)
        status = "done" if vpath.exists() else "idle"
        return (
            {
                "status": status,
                "run_path": run_path,
                "trial_id": trial_id,
                "error_mode": error_mode,
                "video_path": str(vpath) if vpath.exists() else None,
                "message": None,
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
        store = store or {}
        run_path = store.get("run_path")
        if not run_path:
            return no_update, no_update, no_update
        # Nothing to render when the LUT data is missing.
        if store.get("status") == "unavailable":
            return no_update, no_update, no_update
        trial_id = store.get("trial_id")
        error_mode = store.get("error_mode") or "squared"
        vpath = _video_path(run_path, trial_id, error_mode)
        proc_key = f"{run_path}::{trial_id}::{error_mode}"

        # Don't re-launch if already running.
        existing = _render_procs.get(proc_key)
        if existing is not None and existing.poll() is None:
            new_store = {
                "status": "rendering",
                "run_path": run_path,
                "trial_id": trial_id,
                "error_mode": error_mode,
                "video_path": str(vpath),
                "message": None,
            }
            return new_store, True, False

        cmd = [
            "uv",
            "run",
            "tools/render_video.py",
            run_path,
            "--output",
            str(vpath),
            "--error-mode",
            error_mode,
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
            "error_mode": error_mode,
            "video_path": str(vpath),
            "message": None,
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
        error_mode = store.get("error_mode") or "squared"
        proc_key = f"{run_path}::{trial_id}::{error_mode}"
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

        if status == "unavailable":
            return [
                html.Div(
                    store.get("message") or _LUT_MISSING_MESSAGE,
                    style={
                        "color": C_TEXT_MUTED,
                        "fontSize": "12px",
                        "marginTop": "8px",
                        "lineHeight": "1.4",
                    },
                )
            ]

        if status == "error":
            return [
                html.Div(
                    store.get("message")
                    or "Render failed — check the terminal for details.",
                    style={"color": "#b42318", "fontSize": "12px", "marginTop": "8px"},
                )
            ]

        return []  # idle: nothing below the button
