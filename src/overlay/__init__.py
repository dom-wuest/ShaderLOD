"""Shared text-overlay primitives for comparison images and videos."""

from __future__ import annotations

from .draw import compose_comparison_grid, draw_label
from .style import OverlayStyle, load_overlay_style

__all__ = [
    "OverlayStyle",
    "load_overlay_style",
    "draw_label",
    "compose_comparison_grid",
]
