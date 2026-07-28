"""
Sphere parameter optimisation via Slang backward-mode autodiff.
===============================================================

Scene: fixed box + sphere.  We know the reference image (sphere at its true
position and radius) and want to recover both from scratch using gradient
descent on the per-pixel MSE loss.

Algorithm
---------
1. Render reference image with true params (center_true, radius_true).
2. Initialise with random nearby params (center_init, radius_init).
3. Loop up to MAX_STEPS:
   a. Render current params → current image.
   b. Call perPixelGradients for every pixel → sum to get ∂MSE/∂(center, radius).
   c. Print step diagnostics (MSE, gradients, current params).
   d. Save side-by-side PNG: reference | current.
   e. Update:  center -= lr * grad_center
               radius -= lr * grad_radius
   f. Converge if MSE < EPS_MSE.

Outputs (in output/AutoDiff/):
    optimize_step_00.png … optimize_step_NN.png  – reference | current per step
    optimize_history.csv                         – per-step loss, params, errors
    optimize_loss.png                            – image-space MSE over steps
    optimize_param_error.png                     – parameter-space error over steps

Why this diverges from a poor initialisation
--------------------------------------------
The default init (a full radius above the truth) does NOT converge — it is kept
that way on purpose, because the failure is the interesting part:

* **The gradient is silhouette-blind.**  Autodiff differentiates the *shading* at
  the hit point, but the ray-march's hit/miss branch is a discontinuity it cannot
  see.  Moving the sphere sideways changes which pixels it covers — and that
  change contributes nothing to ∂L/∂θ.  Pixels where the reference sphere is but
  the current one is not are pure plateau: they render box or background, both
  `no_diff`, so their derivative is exactly zero.
* **So the only descent direction available is "match the colour where I already
  am".**  With little overlap, the reachable way to lower the loss is to change
  the sphere's own pixels, not to move it onto the target.  That is a genuine
  descent direction for the loss, and it points away from the true parameters —
  which is why the parameter error rises monotonically while the loss is flat.
* **Negative radius is an absorbing state.**  `sdfSphere = length(p−c) − r` is
  everywhere positive for r < 0, so no ray can ever hit the sphere.  Every pixel
  falls into a `no_diff` branch, the gradient becomes exactly zero, and the
  optimiser is frozen at whatever wrong parameters it had.  There is no signal
  left to recover from — it does not diverge so much as die.
* **∂t/∂θ blows up at grazing rays.**  `t += d` accumulates over up to 128
  iterations, and each sphere-dominated step contributes ∂d/∂r = −1.  Near the
  silhouette the march takes many tiny steps, so those pixels emit gradients an
  order of magnitude larger than the rest and can kick a parameter far in one
  step (LR is fixed, and radius is never clamped).

Fixing it properly means giving the loss a coverage term the gradient can see —
a soft/blurred silhouette, an area-sampled edge term, or a reparameterisation of
the discontinuous integrand — plus a positivity constraint on the radius.
"""

from pathlib import Path

import numpy as np
import slangpy as spy
import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont

from common.DeviceUtils import create_spy_device
from optimize_trace import OptimizationTrace


# ── Hyperparameters ───────────────────────────────────────────────────────────

WIDTH, HEIGHT = 256, 256
MAX_STEPS = 150
LR_CENTER = 0.3
LR_RADIUS = 0.3
EPS_MSE = 1e-5

# True scene parameters (must match sphere_optimize.slang constants)
CENTER_TRUE = np.array([0.0, 0.0, 0.0], dtype=np.float32)
RADIUS_TRUE = np.float32(1.0)

# Offset range for random initialisation around the true params
INIT_CENTER_OFFSET = 0.5
INIT_RADIUS_OFFSET = 0.5

# Random seed for reproducibility
RNG_SEED = 42


# ── Helpers ───────────────────────────────────────────────────────────────────


def build_uv_buffer(device, module, height: int, width: int) -> spy.NDBuffer:
    """Create an (H, W, 2) UV grid: (0,0)=top-left … (1,1)=bottom-right."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(uv_np)
    return buf


def render_image(
    module, uv_buf, aspect: float, center: np.ndarray, radius: float
) -> np.ndarray:
    """Return uint8 (H, W, 3) RGB from renderForward."""
    rgba = module.renderForward(
        uv_buf,
        aspect,
        center.tolist(),
        float(radius),
        _result=np.ndarray,
    )
    return (np.clip(rgba[..., :3], 0.0, 1.0) * 255).astype(np.uint8)


def compute_mse_and_gradients(
    device,
    module,
    uv_buf,
    aspect: float,
    center: np.ndarray,
    radius: float,
    ref_np: np.ndarray,
):
    """
    Returns (mse, grad_center, grad_radius) where:
      - mse        : scalar float
      - grad_center: float32 array shape (3,)  — ∂MSE/∂center
      - grad_radius: float32 scalar            — ∂MSE/∂radius

    ref_np is expected as float32 (H, W, 3) in [0, 1].
    """
    # perPixelGradients needs a (H, W, 3) float32 buffer for refColor
    ref_buf = spy.NDBuffer(
        device,
        module.float3.as_struct(),
        shape=(ref_np.shape[0], ref_np.shape[1]),
    )
    ref_buf.copy_from_numpy(ref_np.astype(np.float32))

    grads = module.perPixelGradients(
        uv_buf,
        aspect,
        center.tolist(),
        float(radius),
        ref_buf,
        _result=np.ndarray,
    )  # shape (H, W, 4):  .xyz = ∂L/∂center per pixel,  .w = ∂L/∂radius per pixel

    N = ref_np.shape[0] * ref_np.shape[1]

    grad_center = grads[..., :3].sum(axis=(0, 1)) / N  # (3,)
    grad_radius = float(grads[..., 3].sum()) / N  # scalar

    # Compute MSE from primal render
    current_rgba = module.renderForward(
        uv_buf,
        aspect,
        center.tolist(),
        float(radius),
        _result=np.ndarray,
    )
    current_rgb = np.clip(current_rgba[..., :3], 0.0, 1.0)
    mse = float(np.mean((current_rgb - ref_np) ** 2))

    return mse, grad_center, grad_radius


def _draw_lines(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: list[str],
    fill=(220, 220, 220),
    spacing: int = 13,
) -> None:
    for i, line in enumerate(lines):
        draw.text((x, y + i * spacing), line, fill=fill)


def save_side_by_side(
    ref_img: np.ndarray,
    cur_img: np.ndarray,
    step: int,
    mse: float,
    output_dir: Path,
    true_center: np.ndarray,
    true_radius: float,
    cur_center: np.ndarray,
    cur_radius: float,
) -> np.ndarray:
    """Save reference | current side by side with param captions.  Returns the
    composed RGB uint8 array (for video assembly)."""
    h, w, _ = ref_img.shape
    label_h = 58  # enough for 4 lines of text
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

    path = output_dir / f"optimize_step_{step:02d}.png"
    canvas.save(str(path))
    print(f"  → {path.name}")
    return np.array(canvas)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output" / "AutoDiff"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(include_paths=[sample_dir], enable_debug_layers=False)

    module = spy.Module.load_from_file(
        device, (sample_dir / "sphere_optimize.slang").as_posix()
    )

    aspect = float(WIDTH) / float(HEIGHT)
    uv_buf = build_uv_buffer(device, module, HEIGHT, WIDTH)

    # ── Reference image ───────────────────────────────────────────────────────
    print("Rendering reference image …")
    ref_rgb_u8 = render_image(module, uv_buf, aspect, CENTER_TRUE, RADIUS_TRUE)
    ref_rgb_f32 = ref_rgb_u8.astype(np.float32) / 255.0
    Image.fromarray(ref_rgb_u8).save(str(output_dir / "optimize_reference.png"))
    print(f"  → optimize_reference.png")

    # ── Random initialisation ─────────────────────────────────────────────────
    rng = np.random.default_rng(RNG_SEED)
    center = (
        CENTER_TRUE
        + rng.uniform(-INIT_CENTER_OFFSET, INIT_CENTER_OFFSET, size=3).astype(
            np.float32
        )
        + np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    radius = float(RADIUS_TRUE + rng.uniform(-INIT_RADIUS_OFFSET, INIT_RADIUS_OFFSET))
    # radius = -0.5  # for quick convergence testing

    print(f"\nInitial params:")
    print(f"  center = {center}  (true: {CENTER_TRUE})")
    print(f"  radius = {radius:.4f}          (true: {RADIUS_TRUE:.4f})")

    # ── Optimisation loop ─────────────────────────────────────────────────────
    print(
        f"\n{'Step':>4}  {'MSE':>10}  {'|∇c|':>8}  {'∇r':>8}  "
        f"{'center':>30}  {'radius':>8}"
    )
    print("-" * 80)

    frames: list[np.ndarray] = []
    trace = OptimizationTrace(
        param_names=["cx", "cy", "cz", "r"],
        true_params=[*CENTER_TRUE, float(RADIUS_TRUE)],
        eps_mse=EPS_MSE,
        # center and radius are both world-space lengths, so a plain L2 over all
        # four is meaningful — but they are still worth summarising separately.
        groups={"center": (0, 1, 2), "radius": (3,)},
        param_unit="world units",
    )

    for step in range(MAX_STEPS):
        mse, grad_center, grad_radius = compute_mse_and_gradients(
            device, module, uv_buf, aspect, center, radius, ref_rgb_f32
        )
        trace.record(
            step,
            mse,
            [*center, radius],
            [*grad_center, grad_radius],
        )

        cur_u8 = render_image(module, uv_buf, aspect, center, radius)
        frame = save_side_by_side(
            ref_rgb_u8,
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
            f"{grad_radius:>8.5f}  "
            f"{np.array2string(center, precision=4, suppress_small=True):>30}  "
            f"{radius:>8.4f}"
        )

        if mse < EPS_MSE:
            print(f"\nConverged at step {step}  (MSE={mse:.2e} < {EPS_MSE:.2e})")
            break

        # Gradient descent update
        center = center - LR_CENTER * grad_center
        radius = float(radius - LR_RADIUS * grad_radius)

    else:
        print(f"\nReached MAX_STEPS={MAX_STEPS}.  Final MSE={mse:.6f}")

    print(f"\nFinal params:")
    print(f"  center = {center}  (true: {CENTER_TRUE})")
    print(f"  radius = {radius:.4f}          (true: {RADIUS_TRUE:.4f})")

    # ── Trace export (CSV + plots) ────────────────────────────────────────────
    print()
    trace.write_all(output_dir)

    # ── Video export ──────────────────────────────────────────────────────────
    video_path = output_dir / "optimize.mp4"
    iio.imwrite(
        str(video_path),
        np.stack(frames),  # (T, H, W, 3)
        fps=10,
        codec="libx264",
        quality=8,
    )
    print(f"\n  → {video_path.name}  ({len(frames)} frames @ 10 fps)")
    print(f"\nAll outputs in: {output_dir}")


if __name__ == "__main__":
    main()
