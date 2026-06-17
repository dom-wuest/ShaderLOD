"""Overlay styling config — shared by the dashboard and the comparison video.

The style is read from ``tools/dashboard.json``'s ``"overlay"`` section (any
missing key falls back to the dataclass default), and is re-read on each render
so tweaking the JSON takes effect without restarting the dashboard.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OverlayStyle:
    """Burned-in text-label styling plus comparison-grid composition options.

    Sizes given as ``*_scale`` are fractions of the image height (so labels
    scale with resolution); the matching ``*_px`` field, when set, overrides the
    scaled value with an absolute pixel size.
    """

    # ── Font ──────────────────────────────────────────────────────────────
    font_family: str | None = (
        None  # explicit .ttf path or family name; None ⇒ DejaVu Sans
    )
    bold: bool = True
    font_scale: float = 0.07  # fraction of image height
    font_size_px: int | None = None  # absolute override

    # ── Outline / colors ──────────────────────────────────────────────────
    stroke_width_scale: float = 0.12  # fraction of font size
    stroke_width_px: int | None = None
    text_color: str = "#ffffff"
    stroke_color: str = "#000000"

    # ── Placement ─────────────────────────────────────────────────────────
    corner: str = "tl"  # one of "tl", "tr", "bl", "br"
    margin_scale: float = 0.04  # fraction of image height
    margin_px: int | None = None

    # ── Label text ────────────────────────────────────────────────────────
    max_label_chars: int = 16  # default run-name length before truncation
    speedup_sep: str = " – "
    speedup_suffix: str = "x"
    ms_decimals: int = 2  # decimals for per-frame render durations in the video

    # ── Grid export ───────────────────────────────────────────────────────
    gap_px: int = 6
    background: str = "#ffffff"

    @classmethod
    def from_dict(cls, data: dict | None) -> "OverlayStyle":
        """Build a style from a dict, ignoring unknown keys."""
        names = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in (data or {}).items() if k in names}
        return cls(**known)

    def font_size_for(self, image_height: int) -> int:
        if self.font_size_px is not None:
            return max(1, int(self.font_size_px))
        return max(8, round(self.font_scale * image_height))

    def stroke_width_for(self, font_size: int) -> int:
        if self.stroke_width_px is not None:
            return max(0, int(self.stroke_width_px))
        return max(1, round(self.stroke_width_scale * font_size))

    def margin_for(self, image_height: int) -> int:
        if self.margin_px is not None:
            return max(0, int(self.margin_px))
        return max(0, round(self.margin_scale * image_height))


def _default_config_path() -> Path:
    # src/overlay/style.py → repo root → tools/dashboard.json
    return Path(__file__).resolve().parents[2] / "tools" / "dashboard.json"


def load_overlay_style(path: str | Path | None = None) -> OverlayStyle:
    """Load the overlay style from ``tools/dashboard.json`` (or ``path``).

    Returns defaults if the file is missing or malformed.
    """
    p = Path(path) if path is not None else _default_config_path()
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return OverlayStyle()
    return OverlayStyle.from_dict(data.get("overlay", {}))
