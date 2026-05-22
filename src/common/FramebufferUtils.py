from __future__ import annotations

from pathlib import Path

import slangpy as spy


def save_framebuffer_to_image(
    framebuffer: spy.Texture | spy.TextureView,
    output_path: str | Path,
    srgb_gamma: bool = True,
    async_write: bool = False,
):
    """Save a framebuffer/texture to an image file on disk.

    Dispatches by file extension:
    - ``.exr``: linear RGBA float32 (HDR; ``srgb_gamma`` ignored).
    - other (``.png``, ...): RGB uint8, optionally sRGB-encoded.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bitmap = (
        framebuffer.to_bitmap()
        if isinstance(framebuffer, spy.Texture)
        else framebuffer.texture.to_bitmap()
    )

    if path.suffix.lower() == ".exr":
        converted = bitmap.convert(
            spy.Bitmap.PixelFormat.rgba,
            spy.Bitmap.ComponentType.float32,
            srgb_gamma=False,
        )
    else:
        converted = bitmap.convert(
            spy.Bitmap.PixelFormat.rgb,
            spy.Bitmap.ComponentType.uint8,
            srgb_gamma=srgb_gamma,
        )

    if async_write:
        converted.write_async(str(path))
    else:
        converted.write(str(path))
