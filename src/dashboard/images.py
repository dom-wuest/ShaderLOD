"""Image loading, error-map computation, and base64 encoding for the browser.

Produces ``data:image/png;base64,...`` URLs for ``html.Img`` — not plotly
figures — so it lives in the dashboard layer rather than ``plots``.
"""

from __future__ import annotations

import base64
from pathlib import Path


def _srgb_to_linear(x):
    """Inverse sRGB EOTF — assumes input in [0, 1] float."""
    import numpy as np

    a = 0.055
    return np.where(x <= 0.04045, x / 12.92, ((x + a) / (1 + a)) ** 2.4).astype(
        np.float32
    )


def _linear_to_srgb(x):
    """sRGB OETF — input/output in [0, 1] float."""
    import numpy as np

    a = 0.055
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308, 12.92 * x, (1 + a) * np.power(x, 1 / 2.4) - a
    ).astype(np.float32)


def _load_image_linear(path: Path):
    """Load PNG or EXR as an (H, W, 3) float32 linear-RGB array.

    PNGs are de-gamma'd from sRGB to linear so error metrics are comparable
    against EXR (which is already linear).
    """
    import numpy as np

    if path.suffix.lower() == ".exr":
        import OpenEXR

        with OpenEXR.File(str(path), separate_channels=False) as f:
            channels = f.parts[0].channels
            if "RGBA" in channels:
                pixels = channels["RGBA"].pixels[:, :, :3]
            elif "RGB" in channels:
                pixels = channels["RGB"].pixels[:, :, :3]
            else:
                with OpenEXR.File(str(path), separate_channels=True) as fs:
                    cs = fs.parts[0].channels
                    pixels = np.stack(
                        [cs["R"].pixels, cs["G"].pixels, cs["B"].pixels], axis=2
                    )
        return pixels.astype(np.float32)

    from PIL import Image

    srgb = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return _srgb_to_linear(srgb)


def _load_display_rgb(path: Path):
    """Load an image as a display-ready sRGB uint8 ``PIL.Image`` (RGB).

    PNGs are read as-is; EXRs are sRGB-encoded and clipped to [0, 1] (browsers
    cannot display EXR natively).
    """
    from PIL import Image

    if path.suffix.lower() != ".exr":
        return Image.open(path).convert("RGB")

    import numpy as np

    linear = _load_image_linear(path)
    srgb_u8 = (_linear_to_srgb(linear) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(srgb_u8, "RGB")


def _pil_to_data_url(img) -> str:
    """Encode a ``PIL.Image`` as a base64 PNG data URL (held in memory)."""
    import io

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _encode_image(path: Path) -> str:
    """Encode an image at ``path`` as a base64 PNG data URL for the browser.

    PNG inputs are passed through verbatim. EXR inputs are sRGB-encoded and
    clipped to [0, 1] before being written as PNG bytes (browsers cannot
    display EXR natively). All bytes are held in memory; nothing is written
    to disk.
    """
    if path.suffix.lower() != ".exr":
        with open(path, "rb") as fh:
            return "data:image/png;base64," + base64.b64encode(fh.read()).decode()

    return _pil_to_data_url(_load_display_rgb(path))


# Cache for rendered error-map PNGs keyed by
# ((ref_path, ref_mtime), (inf_path, inf_mtime), mode).
# Modes can be slow on CPU (FLIP ~1s @ 512px), so we keep results across UI toggles.
# The value cache stores the matching scalar error number (MAE/MSE/mean-FLIP).
_ERROR_MAP_CACHE: dict[tuple, str] = {}
_ERROR_RGB_CACHE: dict[tuple, "object"] = {}  # magma-colormapped PIL.Image per key
_ERROR_VALUE_CACHE: dict[tuple, float | None] = {}
_STORED_FLIP_CACHE: dict[tuple, str] = {}


def _file_cache_key(path: Path) -> tuple[str, float]:
    try:
        return (str(path), path.stat().st_mtime)
    except OSError:
        return (str(path), 0.0)


def _apply_magma(scalar):
    """Apply matplotlib magma colormap to a [0,1] scalar map; return uint8 RGB.

    Falls back to grayscale when matplotlib is unavailable.
    """
    import numpy as np

    try:
        import matplotlib.cm as cm

        return (cm.magma(scalar)[:, :, :3] * 255).astype(np.uint8)
    except ImportError:
        gray = (scalar * 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=2)


def _scalar_to_base64_png(scalar) -> str:
    """Colormap a (H, W) [0,1] scalar array and return a base64 PNG data URL."""
    import io

    from PIL import Image

    rgb = _apply_magma(scalar)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _compute_error_scalar(ref, inf, mode: str):
    """Return a (H, W) float32 scalar error map for ``mode`` ∈ {abs, sqr, flip}.

    ``ref`` and ``inf`` are (H, W, 3) linear-RGB float arrays in [0, 1].
    """
    import numpy as np

    if mode == "abs":
        return np.mean(np.abs(ref - inf), axis=2).astype(np.float32)
    if mode == "sqr":
        diff = ref - inf
        return np.mean(diff * diff, axis=2).astype(np.float32)
    if mode == "flip":
        import flip_evaluator

        # `inputsRGB=False` because both arrays are already linear RGB in [0, 1]
        # (we de-gamma sRGB PNGs in `_load_image_linear`). Skip magma — we apply
        # our own colormap downstream so all modes share the same look.
        scalar_map, _mean, _params = flip_evaluator.evaluate(
            np.ascontiguousarray(ref, dtype=np.float32),
            np.ascontiguousarray(inf, dtype=np.float32),
            "LDR",
            inputsRGB=False,
            applyMagma=False,
            computeMeanError=False,
        )
        scalar_map = np.asarray(scalar_map, dtype=np.float32)
        if scalar_map.ndim == 3 and scalar_map.shape[-1] == 1:
            scalar_map = scalar_map[..., 0]
        elif scalar_map.ndim == 3:
            scalar_map = scalar_map.mean(axis=-1)
        return scalar_map
    raise ValueError(f"Unknown error-map mode {mode!r}; expected abs/sqr/flip")


def _normalize_for_display(scalar, mode: str):
    """Map ``scalar`` into [0, 1] for colormapping.

    FLIP is already a perceptual scalar in [0, 1]; we use that range verbatim so
    magnitudes have meaning across runs. abs/sqr have no fixed scale and get
    normalised per-image by their own max.
    """
    import numpy as np

    if mode == "flip":
        return np.clip(scalar, 0.0, 1.0).astype(np.float32)
    max_v = float(scalar.max())
    if max_v <= 0.0:
        return scalar.astype(np.float32)
    return (scalar / max_v).astype(np.float32)


def _error_normalized_and_value(
    ref_path: Path, inf_path: Path, mode: str
) -> tuple[object | None, float | None]:
    """Return a (H, W) [0,1] float32 error map plus its scalar value, or (None, None).

    Shared by the base64-PNG and PIL-image variants. Errors are computed in
    linear light; PNG inputs are de-gamma'd by the loader.
    """
    import numpy as np

    try:
        ref = _load_image_linear(ref_path)
        inf = _load_image_linear(inf_path)
        if ref.shape != inf.shape:
            return None, None

        if mode == "flip":
            import flip_evaluator

            # Single pass yields both the per-pixel map and FLIP's own mean error.
            scalar_map, mean_error, _params = flip_evaluator.evaluate(
                np.ascontiguousarray(ref, dtype=np.float32),
                np.ascontiguousarray(inf, dtype=np.float32),
                "LDR",
                inputsRGB=False,
                applyMagma=False,
                computeMeanError=True,
            )
            scalar = np.asarray(scalar_map, dtype=np.float32)
            if scalar.ndim == 3 and scalar.shape[-1] == 1:
                scalar = scalar[..., 0]
            elif scalar.ndim == 3:
                scalar = scalar.mean(axis=-1)
            value = float(mean_error)
        else:
            scalar = _compute_error_scalar(ref, inf, mode)
            value = float(scalar.mean())

        return _normalize_for_display(scalar, mode), value
    except Exception:
        return None, None


def _compute_error_map_and_value(
    ref_path: Path, inf_path: Path, mode: str = "abs"
) -> tuple[str | None, float | None]:
    """Colormapped error image (base64 PNG) plus its scalar error value.

    ``mode`` ∈ {"abs", "sqr", "flip"}. The value is the mean absolute error (abs),
    mean squared error (sqr), or ``flip_evaluator``'s own mean FLIP error (flip).
    Both results are cached per (paths × mtime × mode).
    """
    cache_key = (_file_cache_key(ref_path), _file_cache_key(inf_path), mode)
    if cache_key in _ERROR_MAP_CACHE:
        return _ERROR_MAP_CACHE[cache_key], _ERROR_VALUE_CACHE.get(cache_key)

    normalized, value = _error_normalized_and_value(ref_path, inf_path, mode)
    if normalized is None:
        return None, None
    png = _scalar_to_base64_png(normalized)
    _ERROR_MAP_CACHE[cache_key] = png
    _ERROR_VALUE_CACHE[cache_key] = value
    return png, value


def _error_map_rgb_and_value(
    ref_path: Path, inf_path: Path, mode: str = "abs"
) -> tuple[object | None, float | None]:
    """Magma-colormapped error map as a ``PIL.Image`` plus its scalar value.

    Same computation and cache key as ``_compute_error_map_and_value`` but
    returns a PIL image so a label can be drawn on top (the cached image is not
    mutated). Returns (None, None) on failure.
    """
    cache_key = (_file_cache_key(ref_path), _file_cache_key(inf_path), mode)
    if cache_key in _ERROR_RGB_CACHE:
        return _ERROR_RGB_CACHE[cache_key], _ERROR_VALUE_CACHE.get(cache_key)

    normalized, value = _error_normalized_and_value(ref_path, inf_path, mode)
    if normalized is None:
        return None, None

    from PIL import Image

    img = Image.fromarray(_apply_magma(normalized), "RGB")
    _ERROR_RGB_CACHE[cache_key] = img
    _ERROR_VALUE_CACHE[cache_key] = value
    return img, value


def labeled_image(path: Path, label: str, style):
    """Display-ready ``PIL.Image`` with ``label`` burned in (empty label ⇒ no text)."""
    from overlay import draw_label

    img = _load_display_rgb(path)
    return draw_label(img, label, style) if label else img


def encode_image_with_label(path: Path, label: str, style) -> str:
    """Base64 PNG data URL of ``path`` with ``label`` burned in."""
    return _pil_to_data_url(labeled_image(path, label, style))


def _compute_error_map_image(
    ref_path: Path, inf_path: Path, mode: str = "abs"
) -> str | None:
    """Return a colormapped error image as a base64 PNG data URL (see ``_compute_error_map_and_value``)."""
    png, _value = _compute_error_map_and_value(ref_path, inf_path, mode)
    return png


def _render_stored_scalar_exr(exr_path: Path) -> str | None:
    """Render a 1-channel float EXR with magma colormap; return base64 PNG.

    Used to display the GPU FLIP error map saved by the pipeline at
    `image_trajectory_point`. Cached by (path × mtime).
    """
    cache_key = (_file_cache_key(exr_path),)
    cached = _STORED_FLIP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        import numpy as np
        import OpenEXR

        with OpenEXR.File(str(exr_path), separate_channels=True) as f:
            channels = f.parts[0].channels
            # Pipeline writes a Y-only (luminance) 1-channel EXR via slangpy.
            if "Y" in channels:
                pixels = channels["Y"].pixels
            elif "R" in channels:
                pixels = channels["R"].pixels
            else:
                # Fall back to first available channel.
                key = next(iter(channels))
                pixels = channels[key].pixels
        scalar = np.asarray(pixels, dtype=np.float32)
        if scalar.ndim == 3 and scalar.shape[-1] == 1:
            scalar = scalar[..., 0]
        normalized = _normalize_for_display(scalar, "flip")
        png = _scalar_to_base64_png(normalized)
        _STORED_FLIP_CACHE[cache_key] = png
        return png
    except Exception:
        return None
