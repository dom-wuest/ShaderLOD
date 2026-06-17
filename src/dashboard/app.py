"""Construct the Dash app: load the index, build the layout, register callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dash import Dash

from run_data import load_output_index

from .callbacks import (
    compare,
    compare_video,
    download,
    inspector,
    navigation,
    video,
)
from .layout import build_layout
from .state import get_run


def build_app(
    output_dir: Path,
    initial_run_dir: Path | None = None,
    orchestrator: Any = None,
    max_runs: int | None = 50,
) -> Dash:
    """Build the run-browser Dash app for ``output_dir``.

    ``orchestrator`` enables remote (B2) run listing/download when provided;
    ``max_runs`` limits the index to the N most recent runs (rounding up to
    whole suites). Both are threaded into the callbacks rather than stored as
    module globals.
    """
    sync_available = orchestrator is not None
    index = load_output_index(output_dir, orchestrator=orchestrator, max_runs=max_runs)
    initial_run_path = str(initial_run_dir) if initial_run_dir is not None else None

    app = Dash(__name__, title="Output run browser", suppress_callback_exceptions=True)
    app.layout = build_layout(index, initial_run_path, sync_available=sync_available)

    inspector.register(app, sync_available=sync_available)
    navigation.register(app)
    compare.register(app)
    download.register(
        app, orchestrator=orchestrator, output_dir=Path(output_dir), max_runs=max_runs
    )
    video.register(app)
    compare_video.register(app)

    # Warm the cache for an initially-selected local run so the first paint is fast.
    if initial_run_path and (Path(initial_run_path) / "summary.json").exists():
        get_run(initial_run_path)

    return app
