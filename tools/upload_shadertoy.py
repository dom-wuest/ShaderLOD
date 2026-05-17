"""Upload shader assets (slangtoys, shadertoys, media) to Backblaze B2.

Usage
-----
    # Upload one shader:
    uv run python tools/upload_shadertoy.py --shader-id Xds3zN

    # Upload all shaders found in shadertoys/:
    uv run python tools/upload_shadertoy.py

    # Explicit repo root (default: directory containing this script's parent):
    uv run python tools/upload_shadertoy.py --repo-root /path/to/repo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/ is on sys.path so sync and shader_cfg modules are importable.
_REPO_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_REPO_ROOT / "src"))


def _discover_shader_ids(repo_root: Path) -> list[str]:
    shadertoys_dir = repo_root / "shadertoys"
    slangtoys_dir = repo_root / "slangtoys"
    ids: set[str] = set()
    if shadertoys_dir.is_dir():
        ids.update(p.name for p in shadertoys_dir.iterdir() if p.is_dir())
    if slangtoys_dir.is_dir():
        ids.update(p.name for p in slangtoys_dir.iterdir() if p.is_dir())
    return sorted(ids)


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

_COL_ID = 14
_COL_SHADERTOY = 11
_COL_SLANGTOY = 12
_COL_MEDIA = 18
_COL_RESULT = 8


def _sep() -> str:
    return (
        "─" * _COL_ID
        + "─┼─"
        + "─" * _COL_SHADERTOY
        + "─┼─"
        + "─" * _COL_SLANGTOY
        + "─┼─"
        + "─" * _COL_MEDIA
        + "─┼─"
        + "─" * _COL_RESULT
    )


def _header() -> str:
    return (
        f"{'Shader ID':<{_COL_ID}} │ "
        f"{'Shadertoy':<{_COL_SHADERTOY}} │ "
        f"{'Slangtoy':<{_COL_SLANGTOY}} │ "
        f"{'Media files':<{_COL_MEDIA}} │ "
        f"{'Result':<{_COL_RESULT}}"
    )


def _format_bool(v: bool | None) -> str:
    if v is None:
        return "—"
    return "✓" if v else "✗"


def _format_row(report: "ShaderUploadReport") -> str:  # noqa: F821 (type-only)
    total = len(report.media)
    ok = sum(1 for _, uploaded in report.media if uploaded)
    if total == 0:
        media_str = "none"
    elif ok == total:
        media_str = f"{ok}/{total} ✓"
    else:
        media_str = f"{ok}/{total} — {total - ok} MISSING"

    result = "OK" if report.success else "PARTIAL" if report.slangtoy_ok else "FAILED"

    return (
        f"{report.shader_id:<{_COL_ID}} │ "
        f"{_format_bool(report.shadertoy_ok):<{_COL_SHADERTOY}} │ "
        f"{_format_bool(report.slangtoy_ok):<{_COL_SLANGTOY}} │ "
        f"{media_str:<{_COL_MEDIA}} │ "
        f"{result:<{_COL_RESULT}}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload shader assets to Backblaze B2."
    )
    parser.add_argument(
        "--shader-id",
        metavar="ID",
        help="Shader ID to upload (default: all shaders in shadertoys/ and slangtoys/).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root (default: auto-detected from script location).",
    )
    parser.add_argument(
        "--no-shadertoy",
        action="store_true",
        help="Skip uploading shadertoys/<id>/shader.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Upload all shaders, even those already present on the remote.",
    )
    args = parser.parse_args()

    repo_root: Path = args.repo_root.resolve()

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
        shader_ids = _discover_shader_ids(repo_root)
        if not shader_ids:
            print("No shader IDs found in shadertoys/ or slangtoys/.", file=sys.stderr)
            return 1
        print(f"Found {len(shader_ids)} shader(s): {', '.join(shader_ids)}\n")

    remote_ids: set[str] = set()
    if not args.force:
        print("Fetching remote shader list…")
        remote_ids = set(orch.list_remote_shader_ids())
        print()

    print(_header())
    print(_sep())

    reports = []
    n_skipped = 0
    for shader_id in shader_ids:
        # Warn + skip if neither shadertoy nor slangtoy dir exists locally.
        shadertoy_present = (
            repo_root / "shadertoys" / shader_id / "shader.json"
        ).exists()
        slangtoy_present = (repo_root / "slangtoys" / shader_id).is_dir()
        if not slangtoy_present and not shadertoy_present:
            print(
                f"{'WARNING':<{_COL_ID}} │ "
                f"{'—':<{_COL_SHADERTOY}} │ "
                f"{'—':<{_COL_SLANGTOY}} │ "
                f"{'—':<{_COL_MEDIA}} │ "
                f"SKIP (no local files)"
            )
            continue

        if shader_id in remote_ids:
            print(
                f"{shader_id:<{_COL_ID}} │ "
                f"{'—':<{_COL_SHADERTOY}} │ "
                f"{'—':<{_COL_SLANGTOY}} │ "
                f"{'—':<{_COL_MEDIA}} │ "
                f"SKIPPED"
            )
            n_skipped += 1
            continue

        report = orch.upload_shader(shader_id, include_shadertoy=not args.no_shadertoy)
        reports.append(report)
        print(_format_row(report))

    n_ok = sum(1 for r in reports if r.success)
    n_failed = sum(1 for r in reports if not r.success)
    print()
    print(
        f"{n_ok} uploaded, {n_skipped} skipped (already on remote), {n_failed} failed"
        f" — {len(shader_ids)} total."
    )
    if any(not r.success for r in reports):
        print("\nErrors:")
        for r in reports:
            if not r.success:
                for err in r.errors:
                    print(f"  [{r.shader_id}] {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
