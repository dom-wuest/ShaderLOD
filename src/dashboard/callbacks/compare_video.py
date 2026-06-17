"""Compare-view comparison-video rendering: launch a subprocess, poll, serve.

Mirrors ``callbacks/video.py`` (the single-run inspector video) but drives the
multi-run ``tools/render_compare_video.py`` from a JSON job spec, reusing the
same temp dir and ``/video/<filename>`` Flask route registered there.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from dash import Input, Output, State, dcc, html, no_update

from overlay import load_overlay_style
from run_data import resolve_trial

from ..components.compare_view import _default_panel_name
from ..state import get_run
from ..theme import C_ACCENT, C_BORDER_LIGHT, C_TEXT_MUTED
from .video import _temp_video_dir  # reuse temp dir + existing /video/<file> route

# Repo root: src/dashboard/callbacks/compare_video.py → parents[3].
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Running compare-render subprocesses keyed by the render key.
_compare_render_procs: dict[str, subprocess.Popen] = {}

_VALID_MODES = {"abs", "sqr", "flip"}


def _local_runs(run_paths):
    return [
        get_run(p) for p in (run_paths or []) if (Path(p) / "summary.json").exists()
    ]


def _build_spec(
    run_paths, selected_trials, names, mode, multiplier, fps, color_correct
) -> tuple[dict | None, str | None]:
    """Build the render job spec, or (None, message) when it can't be rendered."""
    runs = _local_runs(run_paths)
    if len(runs) < 2:
        return None, "Select at least two local runs to render a comparison video."

    # The video re-renders a single shared reference (run 0's canonical shader) for
    # every run, so the runs only need to share the shader + target function — which
    # the compare view already enforces. Guard defensively all the same.
    shader_targets = {(r.shader_id, r.target_function) for r in runs}
    if len(shader_targets) > 1:
        return None, (
            "Cannot render a comparison video for runs with different shaders or "
            "target functions."
        )

    style = load_overlay_style()
    names = names or {}
    run_specs = []
    for idx, (rp, run) in enumerate(zip(run_paths, runs)):
        name = names.get(str(idx + 1)) or _default_panel_name(idx + 1, runs, style)
        trial = resolve_trial(run, idx, selected_trials)
        run_specs.append(
            {
                "run_path": rp,
                "trial_id": trial.trial_id if trial is not None else None,
                "name": name,
            }
        )

    reference_name = names.get("0") or "Reference"
    error_mode = mode if mode in _VALID_MODES else "flip"
    return (
        {
            "runs": run_specs,
            "reference_name": reference_name,
            "error_mode": error_mode,
            "steps_multiplier": max(1, int(multiplier or 1)),
            "fps": max(1, int(fps or 15)),
            "color_correct": bool(color_correct),
        },
        None,
    )


def _render_key(spec: dict) -> str:
    payload = json.dumps(spec, sort_keys=True).encode()
    return "compare_" + hashlib.md5(payload).hexdigest()[:12]


def register(app) -> None:
    @app.callback(
        Output("compare-video-render-store", "data"),
        Output("compare-video-poll-interval", "disabled"),
        Input("view-mode-store", "data"),
        Input("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def reset_compare_video(_mode, _selected_runs):
        # Reset whenever we (re)enter compare or the run set changes.
        return {"status": "idle", "video_path": None, "message": None}, True

    @app.callback(
        Output("compare-video-render-store", "data", allow_duplicate=True),
        Output("compare-render-video-btn", "disabled"),
        Output("compare-video-poll-interval", "disabled", allow_duplicate=True),
        Input("compare-render-video-btn", "n_clicks"),
        State("selected-runs-store", "data"),
        State("compare-trial-selection-store", "data"),
        State("compare-names-store", "data"),
        State("compare-error-mode-store", "data"),
        State("compare-video-multiplier", "value"),
        State("compare-video-fps", "value"),
        State("compare-video-srgb", "value"),
        prevent_initial_call=True,
    )
    def start_compare_video(
        n_clicks, run_paths, selected_trials, names, mode, multiplier, fps, srgb
    ):
        if not n_clicks:
            return no_update, no_update, no_update

        spec, message = _build_spec(
            run_paths,
            selected_trials,
            names,
            mode,
            multiplier,
            fps,
            "srgb" in (srgb or []),
        )
        if spec is None:
            return (
                {"status": "error", "video_path": None, "message": message},
                False,
                True,
            )

        key = _render_key(spec)
        vpath = _temp_video_dir / f"{key}.mp4"
        spec["output"] = str(vpath)

        existing = _compare_render_procs.get(key)
        if existing is not None and existing.poll() is None:
            return (
                {"status": "rendering", "video_path": str(vpath), "message": None},
                True,
                False,
            )

        spec_path = _temp_video_dir / f"{key}.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        cmd = ["uv", "run", "tools/render_compare_video.py", str(spec_path)]
        print(f"[compare-video] Launching render: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT))
        _compare_render_procs[key] = proc

        return (
            {"status": "rendering", "video_path": str(vpath), "message": None},
            True,
            False,
        )

    @app.callback(
        Output("compare-video-render-store", "data", allow_duplicate=True),
        Output("compare-render-video-btn", "disabled", allow_duplicate=True),
        Output("compare-video-poll-interval", "disabled", allow_duplicate=True),
        Input("compare-video-poll-interval", "n_intervals"),
        State("compare-video-render-store", "data"),
        prevent_initial_call=True,
    )
    def poll_compare_video(_n_intervals, store):
        store = store or {}
        if store.get("status") != "rendering":
            return no_update, False, True
        vpath = store.get("video_path")
        key = Path(vpath).stem if vpath else None
        proc = _compare_render_procs.get(key) if key else None
        if proc is None:
            return {**store, "status": "error", "message": None}, False, True
        ret = proc.poll()
        if ret is None:
            return no_update, no_update, no_update  # still running
        if ret == 0 and vpath and Path(vpath).exists():
            print(f"[compare-video] Render complete: {vpath}")
            return {**store, "status": "done"}, False, True
        print(f"[compare-video] Render failed (exit {ret})")
        return {**store, "status": "error", "message": None}, False, True

    @app.callback(
        Output("compare-video-section-content", "children"),
        Input("compare-video-render-store", "data"),
    )
    def update_compare_video_section(store):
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
                            "Rendering… (this can take a while for many frames)",
                            style={
                                "fontSize": "12px",
                                "color": C_TEXT_MUTED,
                                "marginLeft": "10px",
                            },
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center"},
                )
            ]

        if status == "done":
            vpath = store.get("video_path")
            if vpath and Path(vpath).exists():
                name = Path(vpath).name
                return [
                    html.Video(
                        src=f"/video/{name}",
                        controls=True,
                        autoPlay=False,
                        style={
                            "width": "100%",
                            "borderRadius": "6px",
                            "border": f"1px solid {C_BORDER_LIGHT}",
                            "display": "block",
                            "maxHeight": "480px",
                        },
                    ),
                    html.A(
                        "Download MP4",
                        href=f"/video/{name}",
                        download=name,
                        style={
                            "display": "inline-block",
                            "marginTop": "8px",
                            "fontSize": "12px",
                            "fontWeight": "600",
                            "color": C_ACCENT,
                            "textDecoration": "none",
                        },
                    ),
                ]

        if status == "error":
            return [
                html.Div(
                    store.get("message")
                    or "Render failed — check the terminal for details.",
                    style={"color": "#b42318", "fontSize": "12px", "lineHeight": "1.4"},
                )
            ]

        return []  # idle: nothing below the button
