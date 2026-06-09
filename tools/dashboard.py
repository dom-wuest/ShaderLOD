"""Output-wide dashboard for browsing every run in an output directory.

Usage:
    uv run tools/dashboard.py output/
    uv run tools/dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
    uv run tools/dashboard.py output/ --port 8051 --max-runs 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from dashboard.app import build_app  # noqa: E402
from dashboard.state import get_run  # noqa: E402
from run_data import load_output_index  # noqa: E402

try:
    from sync.orchestrator import RunSyncOrchestrator  # type: ignore[import]

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]


def main() -> None:
    parser = argparse.ArgumentParser(description="Output run browser.")
    parser.add_argument(
        "run_path",
        nargs="?",
        default="output",
        help="Path to the output/ directory or a specific run directory (default: output/).",
    )
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--max-runs",
        type=int,
        default=50,
        help="Limit to the N most recent runs (rounding up to whole suites). "
        "Pass 0 for no limit (default: 50).",
    )
    args = parser.parse_args()

    max_runs = None if args.max_runs <= 0 else args.max_runs

    run_path = Path(args.run_path)
    if (run_path / "summary.json").exists():
        output_dir = run_path.parent.parent  # output/runs/<id> → output/
        initial_run_dir = run_path
    else:
        output_dir = run_path
        initial_run_dir = None

    # Try to create a sync orchestrator from environment variables.
    orchestrator = None
    if _SYNC_AVAILABLE:
        try:
            orchestrator = RunSyncOrchestrator.try_create(output_dir)  # type: ignore[union-attr]
            if orchestrator is not None:
                print("[sync] B2 orchestrator active — remote runs will be listed.")
        except Exception:
            pass

    index = load_output_index(output_dir, orchestrator=orchestrator, max_runs=max_runs)
    print(f"Output dir : {index.output_dir}")
    local_count = sum(1 for r in index.runs if r.is_local)
    remote_count = sum(1 for r in index.runs if not r.is_local)
    print(f"Runs shown : {local_count} local, {remote_count} remote-only")
    if max_runs is not None:
        print(f"Run limit  : {max_runs} most recent (whole suites)")
    if initial_run_dir is not None:
        print(f"Initial run : {initial_run_dir.name}")

    if initial_run_dir is not None and (initial_run_dir / "summary.json").exists():
        get_run(str(initial_run_dir))

    app = build_app(
        output_dir, initial_run_dir, orchestrator=orchestrator, max_runs=max_runs
    )
    print(f"Serving at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
