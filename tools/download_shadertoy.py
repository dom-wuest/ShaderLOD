"""Download shader assets (slangtoys, shadertoys, media) from Backblaze B2.

Usage
-----
    # Download one shader:
    uv run python tools/download_shadertoy.py --shader-id Xds3zN

    # Download all shaders found on the remote (skips those already local):
    uv run python tools/download_shadertoy.py

    # Explicit repo root (default: directory containing this script's parent):
    uv run python tools/download_shadertoy.py --repo-root /path/to/repo
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Download result
# ---------------------------------------------------------------------------


@dataclass
class ShaderDownloadResult:
    shader_id: str
    skipped: bool = False
    ok: bool = False
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

_COL_ID = 14
_COL_RESULT = 8
_COL_NOTES = 40


def _sep() -> str:
    return "─" * _COL_ID + "─┼─" + "─" * _COL_RESULT + "─┼─" + "─" * _COL_NOTES


def _header() -> str:
    return (
        f"{'Shader ID':<{_COL_ID}} │ "
        f"{'Result':<{_COL_RESULT}} │ "
        f"{'Notes':<{_COL_NOTES}}"
    )


def _format_row(result: ShaderDownloadResult) -> str:
    if result.skipped:
        label = "SKIPPED"
        notes = "already present locally"
    elif result.ok:
        label = "OK"
        notes = ""
    else:
        label = "FAILED"
        notes = result.errors[0] if result.errors else ""

    return (
        f"{result.shader_id:<{_COL_ID}} │ "
        f"{label:<{_COL_RESULT}} │ "
        f"{notes:<{_COL_NOTES}}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download shader assets from Backblaze B2."
    )
    parser.add_argument(
        "--shader-id",
        metavar="ID",
        help="Shader ID to download (default: all shaders found on the remote).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root (default: auto-detected from script location).",
    )
    args = parser.parse_args()

    repo_root: Path = args.repo_root.resolve()

    from sync.orchestrator import SyncError
    from sync.shader_orchestrator import ShaderSyncOrchestrator

    orch = ShaderSyncOrchestrator.try_create(repo_root)
    if orch is None:
        print(
            "ERROR: B2 not configured. Set B2_KEY_ID, B2_APPLICATION_KEY, "
            "and B2_BUCKET in .env or environment.",
            file=sys.stderr,
        )
        return 1

    if args.shader_id:
        shader_ids = [args.shader_id]
    else:
        print("Fetching remote shader list…")
        shader_ids = orch.list_remote_shader_ids()
        if not shader_ids:
            print("No shaders found on remote.", file=sys.stderr)
            return 1
        print(f"Found {len(shader_ids)} shader(s) on remote: {', '.join(shader_ids)}\n")

    print(_header())
    print(_sep())

    results: list[ShaderDownloadResult] = []
    for shader_id in shader_ids:
        slangtoy_dir = repo_root / "slangtoys" / shader_id
        if slangtoy_dir.is_dir() and any(slangtoy_dir.iterdir()):
            result = ShaderDownloadResult(shader_id=shader_id, skipped=True)
        else:
            result = ShaderDownloadResult(shader_id=shader_id)
            try:
                orch.ensure_shader(shader_id)
                result.ok = True
            except SyncError as exc:
                result.errors.append(str(exc))

        results.append(result)
        print(_format_row(result))

    n_ok = sum(1 for r in results if r.ok)
    n_skipped = sum(1 for r in results if r.skipped)
    n_failed = sum(1 for r in results if not r.ok and not r.skipped)

    print()
    print(
        f"{n_ok} downloaded, {n_skipped} skipped (already local), {n_failed} failed"
        f" — {len(results)} total."
    )

    if n_failed:
        print("\nErrors:")
        for r in results:
            if not r.ok and not r.skipped:
                for err in r.errors:
                    print(f"  [{r.shader_id}] {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
