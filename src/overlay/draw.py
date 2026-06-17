"""Burned-in text labels and comparison-grid composition (Pillow).

Operates on plain ``PIL.Image`` objects so it can be reused by the dashboard
(labeling base64 PNGs) and by the comparison video renderer (labeling uint8
frames) without either depending on the other.
"""

from __future__ import annotations

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .style import OverlayStyle


@lru_cache(maxsize=8)
def _resolve_font_path(family: str | None, bold: bool) -> str | None:
    """Resolve a font family/path to a .ttf path, or None for the PIL default.

    An existing file path is used verbatim; otherwise the name is looked up via
    matplotlib's font manager (already a project dependency), defaulting to
    DejaVu Sans.
    """
    from pathlib import Path

    if family and Path(family).is_file():
        return family
    try:
        from matplotlib import font_manager

        prop = font_manager.FontProperties(
            family=family or "DejaVu Sans",
            weight="bold" if bold else "normal",
        )
        return font_manager.findfont(prop, fallback_to_default=True)
    except Exception:
        return None


@lru_cache(maxsize=32)
def _get_font(
    path: str | None, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path is not None:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_label(
    img: Image.Image,
    text: str,
    style: OverlayStyle,
    *,
    corner: str | None = None,
) -> Image.Image:
    """Return a copy of ``img`` with ``text`` drawn in the given corner.

    Font size, stroke width and margin scale with the image height (unless
    overridden by absolute pixel values in ``style``). The stroke gives the
    glyphs an outline so they stay legible over any background.
    """
    out = img.convert("RGB")
    if not text:
        return out

    w, h = out.size
    font_size = style.font_size_for(h)
    stroke_w = style.stroke_width_for(font_size)
    margin = style.margin_for(h)
    font = _get_font(_resolve_font_path(style.font_family, style.bold), font_size)

    draw = ImageDraw.Draw(out)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Offset so the visible glyph box (not the bbox origin) hugs the margin.
    off_x, off_y = bbox[0], bbox[1]

    place = (corner or style.corner).lower()
    x = margin if place in ("tl", "bl") else w - tw - margin
    y = margin if place in ("tl", "tr") else h - th - margin

    draw.text(
        (x - off_x, y - off_y),
        text,
        font=font,
        fill=style.text_color,
        stroke_width=stroke_w,
        stroke_fill=style.stroke_color,
    )
    return out


def compose_comparison_grid(
    rows: list[list[Image.Image | None]],
    style: OverlayStyle,
) -> Image.Image:
    """Compose a grid of (already-labeled) images into one image.

    ``rows`` is a list of rows, each a list of cells; ``None`` cells render as
    background (e.g. the empty slot under the reference in the error row). Cell
    size is taken from the largest image present; cells are separated by
    ``style.gap_px`` and laid on a ``style.background`` canvas.
    """
    cells = [c for row in rows for c in row if c is not None]
    if not cells:
        raise ValueError("compose_comparison_grid: no images provided")

    cell_w = max(c.width for c in cells)
    cell_h = max(c.height for c in cells)
    n_cols = max(len(row) for row in rows)
    n_rows = len(rows)
    gap = max(0, style.gap_px)

    total_w = n_cols * cell_w + (n_cols - 1) * gap
    total_h = n_rows * cell_h + (n_rows - 1) * gap
    canvas = Image.new("RGB", (total_w, total_h), style.background)

    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell is None:
                continue
            tile = cell.convert("RGB")
            if tile.size != (cell_w, cell_h):
                tile = tile.resize((cell_w, cell_h))
            canvas.paste(tile, (c * (cell_w + gap), r * (cell_h + gap)))
    return canvas
