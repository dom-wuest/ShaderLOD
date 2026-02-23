from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"


def run(cmd: list[str]) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=ROOT)


def ensure_changelog() -> None:
    if CHANGELOG.exists():
        return
    CHANGELOG.write_text("# Changelog\n\n", encoding="utf-8")
    print(f"Created {CHANGELOG.relative_to(ROOT)}")


def main() -> int:
    ensure_changelog()

    run(["uv", "sync", "--group", "dev"])
    run(["uv", "run", "--group", "dev", "prek", "install"])
    run(
        [
            "uv",
            "run",
            "--group",
            "dev",
            "nbstripout",
            "--install",
            "--attributes",
            ".gitattributes",
        ]
    )

    print("Setup complete.")
    print("Next steps:")
    print("  - Commit checks run automatically via git hooks.")
    print("  - Bump version + changelog: uv run --group dev cv bump")
    print("    (fallback alias: uv run --group dev cz bump)")
    print("  - If Commitizen is globally installed: cv bump")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as err:
        print(f"Command failed with exit code {err.returncode}", file=sys.stderr)
        raise
