from __future__ import annotations

from pathlib import Path

import numpy as np
import slangpy as spy


def save_scalar_exr(array: np.ndarray, path: str | Path) -> None:
    """Write a 2D float array to a 1-channel float32 OpenEXR file.

    Used by the pipeline to persist per-pixel error maps (e.g. FLIP). Routed
    through slangpy's Bitmap so the EXR writer matches `save_framebuffer_to_image`.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(
            f"save_scalar_exr expects a 2D (HxW) array, got shape {array.shape}"
        )

    array_f32 = np.ascontiguousarray(array, dtype=np.float32)
    bitmap = spy.Bitmap(
        data=array_f32,
        pixel_format=spy.Bitmap.PixelFormat.y,
        srgb_gamma=False,
    )
    bitmap.write(str(out_path))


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
