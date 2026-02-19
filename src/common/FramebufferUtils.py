from __future__ import annotations

from pathlib import Path

import slangpy as spy


def save_framebuffer_to_image(
    framebuffer: spy.Texture | spy.TextureView,
    output_path: str | Path,
    srgb_gamma: bool = True,
    async_write: bool = False,
):
    """Save a framebuffer/texture to an image file on disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bitmap = (
        framebuffer.to_bitmap()
        if isinstance(framebuffer, spy.Texture)
        else framebuffer.texture.to_bitmap()
    )
    converted = bitmap.convert(
        spy.Bitmap.PixelFormat.rgb,
        spy.Bitmap.ComponentType.uint8,
        srgb_gamma=srgb_gamma,
    )
    if async_write:
        converted.write_async(str(path))
    else:
        converted.write(str(path))
