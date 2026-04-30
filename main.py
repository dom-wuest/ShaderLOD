"""Entry point for the surrogate-training pipeline.

Run as ``uv run python main.py --config <path.json>``. All behaviour is
configured in the JSON file; CLI flags only control logging and dry-run
validation. See ``docs/pipeline.md`` for the schema.
"""

from __future__ import annotations

import sys

from pipeline import run_pipeline


def main() -> int:
    return run_pipeline()


if __name__ == "__main__":
    sys.exit(main())
