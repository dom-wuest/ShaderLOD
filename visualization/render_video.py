"""CLI entrypoint: render trajectory video for a persisted run/trial.

Examples:
    uv run visualization/render_video.py output/Xds3zN_sdSphere_2026-05-13_125242
    uv run visualization/render_video.py output/Xds3zN_sdSphere_2026-05-13_125242 --trial-id 2daodz5c
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from visualization.replay_video import render_run_video


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a run trial along its evaluation trajectory and write an MP4 video."
        )
    )
    parser.add_argument(
        "run_path",
        type=Path,
        help="Path to one run directory (output/<run-id>)",
    )
    parser.add_argument(
        "--trial-id",
        type=str,
        default=None,
        help="Trial id to render (defaults to summary.sweep.best_trial_id)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Output video frame rate (default: 15)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Override replay width instead of using evaluation.correctness_resolution",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Override replay height instead of using evaluation.correctness_resolution",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default="libx264",
        help="Video codec passed to imageio/ffmpeg (default: libx264)",
    )
    parser.add_argument(
        "--error-mode",
        type=str,
        default="squared",
        choices=["absolute", "squared"],
        help="Error panel mode (default: squared)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output video path (default: <run>/generated/video.mp4)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_path = render_run_video(
        run_path=args.run_path,
        trial_id=args.trial_id,
        fps=args.fps,
        render_width=args.width,
        render_height=args.height,
        codec=args.codec,
        error_mode=args.error_mode,
        output_path=args.output,
    )
    print(f"Video written: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
