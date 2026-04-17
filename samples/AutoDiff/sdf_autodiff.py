"""
SDF Autodiff Example
====================
Part 1 – Primal render
    Render a sphere + partially-occluding box using the standard
    FragmentRenderer pipeline (sphere_render.slang).

Part 2 – Gradient d(colour)/d(sphereRadius) via Slang fwd_diff
    Two variants are compared side-by-side:

    Analytical normal  normalize(p − center)
    Finite-diff normal  central-differences of the combined scene SDF

    Key finding: both methods produce nearly identical gradients.
    The ∂sdf/∂r = −1 cancellation in the finite-diff stencil only eliminates
    the *direct* normal-vs-radius dependency (which is zero analytically too).
    The dominant gradient path is r → t_converged → p_hit → normal → shading,
    and both normal formulae capture ∂n/∂r ≈ (I−nnᵀ)/|p|·∂p/∂r identically.

Output images (in output/AutoDiff/):
    sphere_render.png          – fragment-shader render (sphere + box)
    sphere_compute.png         – compute-module primal (sanity check)
    gradient_analytical.png    – ||∂colour/∂r||  with analytical normal
    gradient_finitediff.png    – ||∂colour/∂r||  with finite-diff normal
    gradient_comparison.png    – side-by-side: analytical | finite-diff | |diff|
"""

from pathlib import Path

import numpy as np
import slangpy as spy
from PIL import Image, ImageDraw, ImageFont

from common import save_framebuffer_to_image
from common.DeviceUtils import create_spy_device
from renderer.Headless import HeadlessApp
from renderer.Renderer import FragmentRenderer


# ── Helpers ───────────────────────────────────────────────────────────────────


def mag_to_uint8(mag: np.ndarray) -> np.ndarray:
    """Normalise a float gradient-magnitude image to uint8 [0, 255]."""
    peak = float(mag.max())
    if peak < 1e-8:
        return np.zeros_like(mag, dtype=np.uint8)
    return (np.clip(mag / peak, 0.0, 1.0) * 255).astype(np.uint8)


def make_comparison(
    left: np.ndarray,
    right: np.ndarray,
    diff: np.ndarray,
    labels: list[str],
    label_height: int = 24,
) -> Image.Image:
    """
    Stack three uint8 images side by side with text labels above each panel.
    All inputs must be single-channel (H, W) uint8.
    """
    h, w = left.shape
    canvas = Image.new("L", (w * 3, h + label_height), color=30)
    draw = ImageDraw.Draw(canvas)

    panels = [left, right, diff]
    for col, (arr, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(arr, mode="L"), (col * w, label_height))
        # Centre the label text above each panel
        draw.text((col * w + w // 2, 4), label, fill=220, anchor="mt")

    return canvas


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output" / "AutoDiff"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(include_paths=[sample_dir], enable_debug_layers=False)

    width, height = 512, 512

    # ── Part 1: Fragment-shader render (sphere + box) ─────────────────────────
    print("Part 1: Fragment-shader render (sphere + box) …")
    renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "sphere_render.slang",
        width=width,
        height=height,
    )
    headless = HeadlessApp(device, renderer, output_dir=str(output_dir))
    headless.render_and_save(name_pattern="sphere_render.png")
    print(f"  → {output_dir / 'sphere_render.png'}")

    # ── Part 2: Gradient comparisons via compute module ───────────────────────
    print("\nPart 2: Computing gradients via Slang fwd_diff …")

    module = spy.Module.load_from_file(
        device, (sample_dir / "sphere_gradient.slang").as_posix()
    )

    sphere_radius = 1.0
    aspect_ratio = float(width) / float(height)

    # UV grid: (0,0) = top-left, (1,1) = bottom-right
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)

    uv_buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    uv_buf.copy_from_numpy(uv_np)

    # Primal render from compute module (sanity check)
    color_np = module.renderSphere(
        uv_buf, aspect_ratio, sphere_radius, _result=np.ndarray
    )
    Image.fromarray((np.clip(color_np[..., :3], 0, 1) * 255).astype(np.uint8)).save(
        str(output_dir / "sphere_compute.png")
    )
    print(f"  → {output_dir / 'sphere_compute.png'}")

    # Analytical-normal gradient
    grad_analytical = module.renderSphereGradientAnalytical(
        uv_buf, aspect_ratio, sphere_radius, _result=np.ndarray
    )
    mag_analytical = grad_analytical[..., 3]  # pre-computed magnitude channel
    peak_a = mag_analytical.max()
    print(f"  Analytical  gradient magnitude: max={peak_a:.4f}")

    mag_a_u8 = mag_to_uint8(mag_analytical)
    Image.fromarray(mag_a_u8, mode="L").save(
        str(output_dir / "gradient_analytical.png")
    )
    print(f"  → {output_dir / 'gradient_analytical.png'}")

    # Finite-diff-normal gradient
    grad_finitediff = module.renderSphereGradientFiniteDiff(
        uv_buf, aspect_ratio, sphere_radius, _result=np.ndarray
    )
    mag_finitediff = grad_finitediff[..., 3]
    peak_f = mag_finitediff.max()
    print(f"  Finite-diff gradient magnitude: max={peak_f:.4f}")

    mag_f_u8 = mag_to_uint8(mag_finitediff)
    Image.fromarray(mag_f_u8, mode="L").save(
        str(output_dir / "gradient_finitediff.png")
    )
    print(f"  → {output_dir / 'gradient_finitediff.png'}")

    # Pixel-wise absolute difference (normalised to the analytical peak so the
    # scale is directly comparable to the analytical image)
    abs_diff = np.abs(mag_analytical - mag_finitediff)
    diff_u8 = (np.clip(abs_diff / (peak_a + 1e-8), 0.0, 1.0) * 255).astype(np.uint8)

    # Report how similar they are
    n_differ = int(np.count_nonzero(abs_diff > 1e-4))
    print(
        f"  Pixels with |diff| > 1e-4: {n_differ} / {width * height} "
        f"({100 * n_differ / (width * height):.3f}%)"
    )
    print("  (Both methods give nearly identical gradients — see docstring for why.)")

    # Side-by-side comparison
    comparison = make_comparison(
        left=mag_a_u8,
        right=mag_f_u8,
        diff=diff_u8,
        labels=[
            "Analytical normal",
            "Finite-diff normal",
            "|Difference| (x same scale)",
        ],
    )
    comparison.save(str(output_dir / "gradient_comparison.png"))
    print(f"  → {output_dir / 'gradient_comparison.png'}")

    print(f"\nAll outputs in: {output_dir}")


if __name__ == "__main__":
    main()
