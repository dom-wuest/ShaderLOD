"""
Xds3zN Shadertoy — sphere parameter optimisation via Slang backward-mode autodiff.
====================================================================================

Scene: Inigo Quilez "Primitives" Shadertoy (Xds3zN), converted to slangpy compute.

The sphere at center=(-2, 0.25, 0), radius=0.25 is the optimisation target:
given a reference render at the true params, recover them from a random
initialisation using per-pixel MSE gradients from bwd_diff.

Algorithm
---------
1. Render reference with true params.
2. Initialise with random nearby params.
3. Loop up to MAX_STEPS:
   a. Render current params → current image (via renderPixelOpt).
   b. Sum perPixelGradients → ∂MSE/∂(center, radius).
   c. Print diagnostics; save side-by-side PNG.
   d. Update: center -= lr * grad_center;  radius -= lr * grad_radius.
   e. Converge if MSE < EPS_MSE.

Output (output/AutoDiff/Xds3zN/):
    reference.png               – reference render at true params
    step_00.png … step_NN.png   – side-by-side per step
    optimize.mp4                – full optimisation video
"""

from pathlib import Path

import imageio.v3 as iio
from matplotlib import pyplot as plt
import numpy as np
import slangpy as spy
from PIL import Image, ImageDraw

from common.DeviceUtils import create_spy_device

# ── Hyperparameters ────────────────────────────────────────────────────────────

WIDTH, HEIGHT = 512, 512
MAX_STEPS = 100
LR_CENTER = 0.05
LR_RADIUS = 0.05
EPS_MSE = 1e-5
GRAD_SCALE = 1.0  # Adjusts the magnitude of the gradients (for stable convergence)

# True sphere parameters (as in the Shadertoy map() function)
CENTER_TRUE = np.array([-2.0, 0.25, 0.0], dtype=np.float32)
RADIUS_TRUE = np.float32(0.25)

RNG_SEED = 42


# ── Helpers ────────────────────────────────────────────────────────────────────


def build_uv_buffer(device, module, height: int, width: int) -> spy.NDBuffer:
    """UV grid (H, W, 2): (0,0)=top-left … (1,1)=bottom-right."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(uv_np)
    return buf


def render_reference(module, uv_buf, resolution: list) -> np.ndarray:
    """Render the primal scene (no sphere params; uses map() directly).
    Returns uint8 (H, W, 3)."""
    rgba = module.renderPixel(uv_buf, resolution, _result=np.ndarray)
    return (np.clip(rgba[..., :3], 0.0, 1.0) * 255).astype(np.uint8)


def render_opt(
    module,
    uv_buf,
    resolution: list,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Render with optimisable sphere params. Returns uint8 (H, W, 3)."""
    rgba = module.renderPixelOpt(
        uv_buf,
        resolution,
        center.tolist(),
        float(radius),
        _result=np.ndarray,
    )
    return (np.clip(rgba[..., :3], 0.0, 1.0) * 255).astype(np.uint8)


def compute_gradients(
    device,
    module,
    uv_buf,
    resolution: list,
    center: np.ndarray,
    radius: float,
    ref_f32: np.ndarray,
):
    """Returns (mse, grad_center[3], grad_radius)."""
    ref_buf = spy.NDBuffer(
        device,
        module.float3.as_struct(),
        shape=(ref_f32.shape[0], ref_f32.shape[1]),
    )
    ref_buf.copy_from_numpy(ref_f32.astype(np.float32))

    grads = module.perPixelGradients(
        uv_buf,
        resolution,
        center.tolist(),
        float(radius),
        ref_buf,
        _result=np.ndarray,
    )  # (H, W, 4): .xyz = ∂L/∂center per pixel, .w = ∂L/∂radius per pixel

    N = ref_f32.shape[0] * ref_f32.shape[1]
    grad_center = grads[..., :3].sum(axis=(0, 1)) / N
    grad_radius = float(grads[..., 3].sum()) / N

    cur_rgba = module.renderPixelOpt(
        uv_buf,
        resolution,
        center.tolist(),
        float(radius),
        _result=np.ndarray,
    )
    cur_rgb = np.clip(cur_rgba[..., :3], 0.0, 1.0)
    mse = float(np.mean((cur_rgb - ref_f32) ** 2))

    return mse, grad_center, grad_radius


def _draw_lines(draw, x, y, lines, fill=(220, 220, 220), spacing=13):
    for i, line in enumerate(lines):
        draw.text((x, y + i * spacing), line, fill=fill)


def save_side_by_side(
    ref_img,
    cur_img,
    step,
    mse,
    output_dir,
    true_center,
    true_radius,
    cur_center,
    cur_radius,
):
    h, w, _ = ref_img.shape
    label_h = 58
    canvas = Image.new("RGB", (w * 2, h + label_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(ref_img), (0, label_h))
    canvas.paste(Image.fromarray(cur_img), (w, label_h))

    cx, cy, cz = true_center
    _draw_lines(
        draw,
        4,
        4,
        [
            "Reference (true)",
            f"center ({cx:+.3f}, {cy:+.3f}, {cz:+.3f})",
            f"radius  {true_radius:.4f}",
        ],
    )
    ox, oy, oz = cur_center
    _draw_lines(
        draw,
        w + 4,
        4,
        [
            f"Step {step:02d}   MSE {mse:.5f}",
            f"center ({ox:+.3f}, {oy:+.3f}, {oz:+.3f})",
            f"radius  {cur_radius:.4f}",
        ],
    )
    path = output_dir / f"step_{step:02d}.png"
    canvas.save(str(path))
    print(f"  → {path.name}")
    return np.array(canvas)


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output" / "AutoDiff" / "Xds3zN"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(include_paths=[sample_dir], enable_debug_layers=False)
    module = spy.Module.load_from_file(
        device, (sample_dir / "Xds3zN_optimize.slang").as_posix()
    )

    resolution = [float(WIDTH), float(HEIGHT)]
    uv_buf = build_uv_buffer(device, module, HEIGHT, WIDTH)

    # ── Phase 1: reference render ─────────────────────────────────────────────
    # Use renderPixelOpt with the true params so reference and optimizer share
    # the exact same render path (camera, no SSAA, gamma).  This ensures MSE→0
    # when the optimiser converges to the true params.
    print("Rendering reference image …")
    ref_u8 = render_opt(module, uv_buf, resolution, CENTER_TRUE, RADIUS_TRUE)
    ref_f32 = ref_u8.astype(np.float32) / 255.0
    Image.fromarray(ref_u8).save(str(output_dir / "reference.png"))
    print(f"  → reference.png")

    # ── Phase 2: optimisation ─────────────────────────────────────────────────
    rng = np.random.default_rng(RNG_SEED)
    center = CENTER_TRUE + rng.uniform(-0.2, 0.2, size=3).astype(np.float32)
    radius = float(RADIUS_TRUE + rng.uniform(-0.12, 0.12))

    print(f"\nInitial params:")
    print(f"  center = {center}  (true: {CENTER_TRUE})")
    print(f"  radius = {radius:.4f}  (true: {float(RADIUS_TRUE):.4f})")

    print(
        f"\n{'Step':>4}  {'MSE':>10}  {'|∇c|':>8}  {'∇r':>9}  "
        f"{'center':>32}  {'radius':>8}"
    )
    print("-" * 82)

    frames: list[np.ndarray] = []
    loss: list[float] = []

    for step in range(MAX_STEPS):
        mse, grad_center, grad_radius = compute_gradients(
            device, module, uv_buf, resolution, center, radius, ref_f32
        )
        loss.append(mse)

        cur_u8 = render_opt(module, uv_buf, resolution, center, radius)
        frame = save_side_by_side(
            ref_u8,
            cur_u8,
            step,
            mse,
            output_dir,
            true_center=CENTER_TRUE,
            true_radius=float(RADIUS_TRUE),
            cur_center=center,
            cur_radius=float(radius),
        )
        frames.append(frame)

        print(
            f"{step:>4}  {mse:>10.6f}  {float(np.linalg.norm(grad_center)):>8.5f}  "
            f"{grad_radius:>9.5f}  "
            f"{np.array2string(center, precision=4, suppress_small=True):>32}  "
            f"{radius:>8.4f}"
        )

        if mse < EPS_MSE:
            print(f"\nConverged at step {step}  (MSE={mse:.2e})")
            break

        center = center - LR_CENTER * GRAD_SCALE * grad_center
        radius = float(radius - LR_RADIUS * GRAD_SCALE * grad_radius)
    else:
        print(f"\nReached MAX_STEPS={MAX_STEPS}.  Final MSE={mse:.6f}")

    print(f"\nFinal params:")
    print(f"  center = {center}  (true: {CENTER_TRUE})")
    print(f"  radius = {radius:.4f}  (true: {float(RADIUS_TRUE):.4f})")

    video_path = output_dir / "optimize.mp4"
    iio.imwrite(str(video_path), np.stack(frames), fps=10, codec="libx264", quality=8)
    print(f"\n  → {video_path.name}  ({len(frames)} frames @ 10 fps)")
    print(f"\nAll outputs in: {output_dir}")

    # Plot the loss over time
    plt.figure(figsize=(10, 6))
    plt.plot(loss)
    plt.title("Optimization Loss")
    plt.xlabel("Step")
    plt.ylabel("MSE")
    plt.savefig(output_dir / "loss.png")
    plt.close()


if __name__ == "__main__":
    main()
