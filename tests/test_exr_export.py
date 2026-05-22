"""Round-trip test for EXR framebuffer export.

Renders a frame, exports it as EXR via ``save_framebuffer_to_image``, then
loads the EXR back with OpenEXR and verifies the pixel data matches the
numpy array downloaded directly from the GPU framebuffer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import OpenEXR
import pytest
import slangpy as spy

from common import create_spy_device, save_framebuffer_to_image
from renderer.Renderer import FragmentRenderer


@pytest.fixture(scope="module")
def device() -> spy.Device:
    try:
        return create_spy_device(enable_debug_layers=False)
    except Exception as exc:
        pytest.skip(f"No compatible Slangpy/Vulkan device available: {exc}")


def _load_exr_rgba(path: Path) -> np.ndarray:
    """Load an EXR as an (H, W, 4) float32 array in RGBA order.

    With ``separate_channels=False`` the OpenEXR binding groups R/G/B/A into
    a single combined ``Channel`` named ``"RGBA"`` whose ``.pixels`` array is
    (H, W, 4) in RGBA order. If channels were not combinable (e.g. only RGB
    present, or extra channels), we fall back to ``separate_channels=True``.
    """
    with OpenEXR.File(str(path), separate_channels=False) as f:
        part = f.parts[0]
        channels = part.channels
        if "RGBA" in channels:
            return channels["RGBA"].pixels.astype(np.float32)
        if "RGB" in channels:
            rgb = channels["RGB"].pixels.astype(np.float32)
            alpha = np.ones((rgb.shape[0], rgb.shape[1], 1), dtype=np.float32)
            return np.concatenate([rgb, alpha], axis=2)

    with OpenEXR.File(str(path), separate_channels=True) as f:
        part = f.parts[0]
        channels = part.channels
        missing = {"R", "G", "B"} - set(channels.keys())
        assert not missing, f"EXR is missing channels {missing}; got {list(channels)}"
        r = channels["R"].pixels.astype(np.float32)
        g = channels["G"].pixels.astype(np.float32)
        b = channels["B"].pixels.astype(np.float32)
        a = (
            channels["A"].pixels.astype(np.float32)
            if "A" in channels
            else np.ones_like(r)
        )
        return np.stack([r, g, b, a], axis=2)


def test_exr_export_roundtrip(device: spy.Device, tmp_path: Path) -> None:
    shader_path = (
        Path(__file__).resolve().parent.parent
        / "samples"
        / "RenderApps"
        / "simple_gradient.slang"
    )
    assert shader_path.exists(), f"Test shader not found: {shader_path}"

    width, height = 64, 48
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=width,
        height=height,
    )

    uniforms = {
        "iTime": 1.25,
        "iFrame": 7,
        "iResolution": spy.float2(float(width), float(height)),
        "iMouse": spy.float2(10.0, 20.0),
    }

    framebuffer = renderer.render(uniforms)
    gpu_np = framebuffer.to_numpy()
    assert gpu_np.shape == (height, width, 4), f"Unexpected GPU shape: {gpu_np.shape}"
    assert gpu_np.dtype == np.float32, f"Unexpected GPU dtype: {gpu_np.dtype}"

    output_path = tmp_path / "frame.exr"
    save_framebuffer_to_image(framebuffer, output_path)
    assert output_path.exists() and output_path.stat().st_size > 0

    loaded = _load_exr_rgba(output_path)
    assert loaded.shape == gpu_np.shape, (
        f"Loaded EXR shape {loaded.shape} != GPU shape {gpu_np.shape}"
    )

    # If slangpy stored as half-float, we lose precision (~1e-3). Try exact
    # first to learn the truth; loosen only on first failure.
    if not np.array_equal(loaded, gpu_np):
        max_abs = float(np.max(np.abs(loaded - gpu_np)))
        # Half-float has ~11 bits mantissa → relative error ~5e-4 for values near 1.
        assert np.allclose(loaded, gpu_np, atol=1e-3, rtol=1e-3), (
            f"EXR round-trip mismatch beyond half-float tolerance: max|Δ|={max_abs}"
        )
        # Surface what the test discovered about slangpy's EXR precision.
        print(
            f"[info] EXR round-trip is not bit-exact: max|Δ|={max_abs:.3e} "
            f"(consistent with half-float storage)"
        )
