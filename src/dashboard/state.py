"""Process-wide run cache for the dashboard.

A single-user local tool, so a plain module-level cache is fine. Centralised
here so every view, layout and callback shares one accessor.
"""

from __future__ import annotations

from run_data import RunData, load_run

_run_cache: dict[str, RunData] = {}


def get_run(run_dir_str: str) -> RunData:
    """Load (and cache) the full :class:`RunData` for a run directory."""
    if run_dir_str not in _run_cache:
        _run_cache[run_dir_str] = load_run(run_dir_str)
    return _run_cache[run_dir_str]


def reset_cache() -> None:
    _run_cache.clear()
