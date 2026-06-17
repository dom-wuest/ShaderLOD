"""CLI entrypoint: render a labeled multi-run comparison video from a job spec.

The dashboard's compare view writes a JSON spec and launches this tool. The spec
holds the runs (with resolved trial ids and edited labels), the selected error
metric, the steps multiplier and fps, and the output path.

Example spec:
    {
      "runs": [
        {"run_path": "output/runs/AbC_...", "trial_id": "trial_0002", "name": "MLP"},
        {"run_path": "output/runs/XyZ_...", "trial_id": "trial_0001", "name": "LUT"}
      ],
      "reference_name": "Reference",
      "error_mode": "flip",
      "steps_multiplier": 10,
      "fps": 15,
      "output": "/tmp/compare.mp4"
    }

Usage:
    uv run tools/render_compare_video.py spec.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from visualization.replay_video import render_comparison_video  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a multi-run comparison video from a JSON job spec."
    )
    parser.add_argument("spec", type=Path, help="Path to the job-spec JSON file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))

    output_path = render_comparison_video(
        runs=spec["runs"],
        reference_name=spec.get("reference_name", "Reference"),
        error_mode=spec.get("error_mode", "flip"),
        steps_multiplier=int(spec.get("steps_multiplier", 1)),
        fps=int(spec.get("fps", 15)),
        codec=spec.get("codec", "libx264"),
        color_correct=bool(spec.get("color_correct", True)),
        output_path=spec["output"],
    )
    print(f"Comparison video written: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
