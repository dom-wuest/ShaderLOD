"""
Parameter optimisation via Slang backward-mode autodiff.
===============================================================

Recovers a sphere's (center.xyz, radius) from an image of Inigo Quilez's
"Raymarching - Primitives" scene, by Adam on the per-pixel MSE.

Each step backpropagates through a random BATCH_SHAPE batch of pixels rather than
the whole frame, so the gradient cost is independent of render resolution (the
same scheme as lt2GRD_differentiable.py / lt2GRD_e2e.py).  The full image is
rendered only for the reference, the initial diagnostics, the sampled video
frames, and the final result.

Outputs (in output/AutoDiff/Xds3zN_differentiable/):
    optimize_reference.png                       – render at the true params
    optimize_initial.png                         – render at the perturbed init
    optimize_final.png                           – render at the recovered params
    optimize_initial_mse.png                     – per-pixel squared error
    optimize_initial_gradients_center.png        – per-pixel ∂L/∂center at the init
    optimize_initial_gradients_radius.png        – per-pixel ∂L/∂radius at the init
    optimize.mp4                                 – reference | current, sampled
    optimize_history.csv                         – per-step loss, params, errors
    optimize_loss.png                            – image-space MSE over steps
    optimize_param_error.png                     – parameter-space error over steps

Why this one is hard
--------------------
This scene is far less forgiving than lt2GRD, and the parameter-error plot is the
tool that tells you which failure you are looking at:

* **The sphere is culled by a bounding box that does not move with it.**  In
  Xds3zN_differentiable.slang, `map()` only evaluates sdSphere when the march
  position is inside a FIXED box — centre (-2.0, 0.3, 0.25), half-extents
  (0.3, 0.3, 1.0), so x ∈ [-2.3,-1.7], y ∈ [0.0,0.6].  It is iq's standard
  bounding-volume speedup and it is `no_diff`.  Ground truth (-2.0, 0.25, 0.0) r
  0.25 only just fits.  Push the centre out of that box and the sphere is
  invisible: the loss goes flat and the gradient becomes *exactly* zero — the
  same absorbing state as a negative radius in sphere_optimize.py.  A partly
  contained sphere is sliced by an invisible plane, which is a genuine source of
  discontinuous gradients.  Watch for runs of exact zeros in the grad_* columns
  of the CSV: that is culling, not noise.
* **Genuinely noisy gradients**, on top of that: a 70-step sphere-trace with a
  data-dependent break, `opU`'s min-select flipping at occlusion boundaries,
  calcSoftshadow/calcAO marching with early exits, the hard `clamp(col, 0, 1)`
  that zeroes gradients wherever the image saturates, and `pow(col, 0.4545)`
  whose derivative is unbounded as col → 0, amplifying gradients in dark regions.

Noisy gradients are sign-unstable but non-zero; culled gradients are identically
zero.  The CSV distinguishes them.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy
import imageio.v3 as iio
from PIL import Image, ImageDraw

from common.DeviceUtils import create_spy_device
from optimize_trace import OptimizationTrace


# ── Hyperparameters ───────────────────────────────────────────────────────────

WIDTH, HEIGHT = 1024, 1024
MAX_STEPS = 1000
LR = 0.01
EPS_MSE = 1e-5

# Adam moments.  beta2 = 0.99 rather than the usual 0.999: beta2 sets how long the
# step-size normaliser remembers past gradient magnitudes (~1/(1-beta2) steps), and
# a shorter memory tracks a shrinking gradient scale instead of throttling the step
# size long after the opening gradients are gone.
BETAS = (0.9, 0.99)

# Each step backpropagates through this many randomly chosen pixels of the
# reference grid instead of the whole image, which decouples the gradient cost
# from render resolution.  The full WIDTH x HEIGHT image is still rendered for the
# reference, the diagnostics, the sampled frames, and the final result.
BATCH_SHAPE = (256, 256)  # 65536 samples/step, 25% of a 512² frame

# Logging intervals, so long runs stay cheap: every step would print MAX_STEPS
# lines and hold MAX_STEPS full-size frames in RAM before the video is encoded.
# The full-image MSE is only measured on these steps — every other step sees the
# batch loss alone, which is the whole point of batching.
LOG_EVERY = 10
FRAME_EVERY = 10

# The fixed bounding volume in map() that culls the sphere (see the module
# docstring).  Used only for the start-up warning.
CULL_BOX_CENTER = np.array([-2.0, 0.3, 0.25], dtype=np.float32)
CULL_BOX_HALF_EXTENTS = np.array([0.3, 0.3, 1.0], dtype=np.float32)

INITIAL_PARAMS = np.array(
    [-2.0, 0.25, 0.0, 0.25], dtype=np.float32
)  # (center.x, center.y, center.z, radius)

# Offset range for random initialisation around the true params
INITIAL_OFFSET = np.array(
    [0.5, 0.5, 0.5, 0.5], dtype=np.float32
)  # (center.x, center.y, center.z, radius)

# Random seed for reproducibility
RNG_SEED = 42


# ── Optimiser ─────────────────────────────────────────────────────────────────


class Adam:
    """Adam (Kingma & Ba 2015) over the (center.xyz, radius) vector.

    Drop-in replacement for `params -= LR * grad`.  What it buys here is the
    per-coordinate division by sqrt(v): a coordinate whose gradient is
    persistently tiny still gets a step of order LR, so a flat direction of the
    loss is crossed in O(distance / LR) steps instead of the O(1 / (LR * lambda))
    that plain descent needs.  The running average of m also damps the sign-flipping
    gradients this scene produces at silhouettes and occlusion boundaries.
    """

    def __init__(
        self,
        lr: float,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self.m: np.ndarray | None = None
        self.v: np.ndarray | None = None

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        g = grad.astype(np.float64)
        if self.m is None:
            self.m = np.zeros_like(g)
            self.v = np.zeros_like(g)

        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * g * g

        # Bias correction — without it the first steps are damped towards zero.
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)

        update = params.astype(np.float64) - self.lr * m_hat / (
            np.sqrt(v_hat) + self.eps
        )
        return update.astype(params.dtype)


# ── Helpers ───────────────────────────────────────────────────────────────────
@dataclass
class ShadertoyParams:
    iTime: float
    iResolution: np.ndarray  # shape (3,) float32
    iFrame: int
    iMouse: np.ndarray  # shape (4,) float32


def to_u8(img: np.ndarray) -> np.ndarray:
    """Clip an unclipped float32 RGB image into displayable uint8."""
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def build_uv_grid(height: int, width: int) -> np.ndarray:
    """Create an (H, W, 2) UV grid: (0,0)=top-left … (1,1)=bottom-right."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(1.0, 0.0, height, dtype=np.float32)
    return np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)


def build_uv_buffer(device, module, height: int, width: int) -> spy.NDBuffer:
    """Upload build_uv_grid as an (H, W) NDBuffer of float2."""
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(build_uv_grid(height, width))
    return buf


def sample_pixel_batch(
    rng: np.random.Generator,
    uv_np: np.ndarray,
    ref_np: np.ndarray,
    batch_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a random batch of pixels from the full-resolution reference grid.

    Returns (uv, ref) shaped (*batch_shape, 2) and (*batch_shape, 3).  Sampling
    whole pixel indices rather than continuous UVs means the reference colour is
    the exact value rendered at that UV — no interpolation, no resampling error.
    """
    h, w = ref_np.shape[:2]
    n = batch_shape[0] * batch_shape[1]
    iy = rng.integers(0, h, size=n)
    ix = rng.integers(0, w, size=n)
    uv = uv_np[iy, ix].reshape(*batch_shape, 2)
    ref = ref_np[iy, ix].reshape(*batch_shape, 3)
    return np.ascontiguousarray(uv), np.ascontiguousarray(ref)


def render_image(
    module, uv_buf, uniforms: ShadertoyParams, params: np.ndarray
) -> np.ndarray:
    """Return float32 (H, W, 3) unclipped RGB from renderImage."""
    rgba = module.renderImage(
        uv_buf,
        uniforms.iResolution.tolist(),
        float(uniforms.iTime),
        int(uniforms.iFrame),
        uniforms.iMouse.tolist(),
        params.tolist(),
        _result=np.ndarray,
    )
    return rgba[..., :3].astype(np.float32)


def compute_mse_and_gradients(
    device,
    module,
    uv_buf,
    uniforms: ShadertoyParams,
    params: np.ndarray,
    ref_np: np.ndarray,
):
    """
    Returns (mse, grad_center, grad_radius) where:
      - mse        : float32 array with squared error for each pixel
      - grads      : (H, W, 4) float32 array with gradients for (center.x, center.y, center.z, radius) per pixel

    ref_np is expected as float32 (H, W, 3) in [0, 1].
    """
    # perPixelGradients needs a (H, W, 3) float32 buffer for refColor
    ref_buf = spy.NDBuffer(
        device,
        module.float3.as_struct(),
        shape=(ref_np.shape[0], ref_np.shape[1]),
    )
    ref_buf.copy_from_numpy(ref_np.astype(np.float32))

    mse = module.perPixelSquaredError(
        uv_buf,
        uniforms.iResolution.tolist(),
        uniforms.iTime,
        uniforms.iFrame,
        uniforms.iMouse.tolist(),
        params.tolist(),
        ref_buf,
        _result=np.ndarray,
    )

    grads = module.perPixelGradient(
        uv_buf,
        uniforms.iResolution.tolist(),
        uniforms.iTime,
        uniforms.iFrame,
        uniforms.iMouse.tolist(),
        params.tolist(),
        ref_buf,
        _result=np.ndarray,
    )

    return mse, grads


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
    composed RGB uint8 array (for video assembly).

    ref_img and cur_img are expected as float32 (H, W, 3) unclipped RGB arrays."""
    h, w, _ = ref_img.shape
    label_h = 58  # enough for 4 lines of text
    canvas = Image.new("RGB", (w * 2, h + label_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(Image.fromarray(to_u8(ref_img)), (0, label_h))
    canvas.paste(Image.fromarray(to_u8(cur_img)), (w, label_h))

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
    # canvas.save(str(path))
    # print(f"  → {path.name}")
    return np.array(canvas)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = (
        sample_dir.parent.parent / "output" / "AutoDiff" / "Xds3zN_differentiable"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    module = spy.Module.load_from_file(
        device, (sample_dir / "Xds3zN_differentiable.slang").as_posix()
    )

    uniforms = ShadertoyParams(
        iTime=38.0,
        iResolution=np.array([WIDTH, HEIGHT, 0], dtype=np.float32),
        iFrame=32,
        iMouse=np.array([0, 0, 0, 0], dtype=np.float32),
    )
    uv_buf = build_uv_buffer(device, module, HEIGHT, WIDTH)

    # ── Reference image ───────────────────────────────────────────────────────
    print("Rendering reference image …")
    ref_rgb_f32 = render_image(module, uv_buf, uniforms, INITIAL_PARAMS)
    Image.fromarray(to_u8(ref_rgb_f32)).save(str(output_dir / "optimize_reference.png"))
    print(f"  → optimize_reference.png")

    # ── Random initialisation ─────────────────────────────────────────────────
    rng = np.random.default_rng(RNG_SEED)
    curr_params = INITIAL_PARAMS + rng.uniform(
        -INITIAL_OFFSET, INITIAL_OFFSET, size=INITIAL_PARAMS.shape
    ).astype(np.float32)
    print(f"Initial params:")
    print(f"  center = {curr_params[:3]}  (true: {INITIAL_PARAMS[:3]})")
    print(f"  radius = {curr_params[3]:.4f}  (true: {float(INITIAL_PARAMS[3]):.4f})")

    # The sphere is only evaluated inside a fixed, no_diff bounding box (see the
    # module docstring).  Outside it the sphere is invisible and the gradient is
    # exactly zero, so say so up front rather than leaving it to be inferred from
    # a flat loss curve.
    overhang = (
        np.abs(curr_params[:3] - CULL_BOX_CENTER)
        + curr_params[3]
        - CULL_BOX_HALF_EXTENTS
    )
    if np.any(overhang > 0.0):
        axes = ", ".join(
            f"{ax}+{ov:.3f}" for ax, ov in zip("xyz", overhang) if ov > 0.0
        )
        print(
            f"  WARNING: sphere starts outside its cull box on {axes} — it is "
            f"partly or wholly invisible, so those gradients will read exactly 0."
        )

    # ── Render initial image ────────────────────────────────────────────────────
    print("Rendering initial image …")
    cur_rgb_f32 = render_image(module, uv_buf, uniforms, curr_params)
    Image.fromarray(to_u8(cur_rgb_f32)).save(str(output_dir / "optimize_initial.png"))
    print(f"  → optimize_initial.png")

    # ── Render MSE ───────────────────────────────────────────────────────
    print("Computing initial MSE and gradients …")
    mse, grad = compute_mse_and_gradients(
        device, module, uv_buf, uniforms, curr_params, ref_rgb_f32
    )
    mse_uint8 = (np.clip(mse, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(mse_uint8).save(str(output_dir / "optimize_initial_mse.png"))
    print(f"  → optimize_initial_mse.png")

    print(
        f"Gradients shape: {grad.shape}, grad range: [{grad.min():.3f}, {grad.max():.3f}]"
    )
    grad_center = grad[:, :, :3]
    grad_radius = grad[:, :, 3]
    grad_center_uint8 = (np.clip(grad_center, -1.0, 1.0) * 127 + 128).astype(np.uint8)
    Image.fromarray(grad_center_uint8).save(
        str(output_dir / "optimize_initial_gradients_center.png")
    )
    print(f"  → optimize_initial_gradients_center.png")
    grad_radius_uint8 = (np.clip(grad_radius, -1.0, 1.0) * 127 + 128).astype(np.uint8)
    Image.fromarray(grad_radius_uint8).save(
        str(output_dir / "optimize_initial_gradients_radius.png")
    )
    print(f"  → optimize_initial_gradients_radius.png")

    # ── Optimization loop ───────────────────────────────────────────────────────
    print("Starting optimization loop …")
    video_frames = []
    # center and radius are both world-space lengths, so a plain L2 over all four
    # is meaningful — but they are still worth summarising separately.
    trace = OptimizationTrace(
        param_names=["cx", "cy", "cz", "r"],
        true_params=INITIAL_PARAMS,
        eps_mse=EPS_MSE,
        groups={"center": (0, 1, 2), "radius": (3,)},
        param_unit="world units",
    )
    optimizer = Adam(lr=LR)

    # Reused across steps: only the contents change, not the allocation.
    uv_np = build_uv_grid(HEIGHT, WIDTH)
    batch_uv_buf = spy.NDBuffer(device, module.float2.as_struct(), shape=BATCH_SHAPE)

    for step in range(1, MAX_STEPS + 1):
        # Gradients come from a random pixel batch, not the whole frame.
        batch_uv, batch_ref = sample_pixel_batch(rng, uv_np, ref_rgb_f32, BATCH_SHAPE)
        batch_uv_buf.copy_from_numpy(batch_uv)

        mse, grad = compute_mse_and_gradients(
            device, module, batch_uv_buf, uniforms, curr_params, batch_ref
        )
        loss = mse.mean()

        # perPixelGradient returns a float4, so this is (cx, cy, cz, r) at once.
        grad_mean = grad.mean(axis=(0, 1), dtype=np.float32)

        # Record before the update: these are the params and gradients that
        # produced `loss`.  (Every step is traced — the CSV is cheap.)
        trace.record(step, loss, curr_params, grad_mean)

        # Update params with an Adam step
        curr_params = optimizer.step(curr_params, grad_mean)

        # Full-resolution render and side-by-side frame, on frame steps only —
        # batching buys nothing if every step still pays for a full render.
        full_mse = None
        if step % FRAME_EVERY == 0 or step == 1:
            cur_rgb_f32 = render_image(module, uv_buf, uniforms, curr_params)
            # Same convention as perPixelSquaredError: per-pixel sum over the
            # three channels, averaged over pixels.  Averaging over channels too
            # would report a third of this and quietly rescale EPS_MSE.
            full_mse = float(np.sum((cur_rgb_f32 - ref_rgb_f32) ** 2, axis=2).mean())
            video_frames.append(
                save_side_by_side(
                    ref_rgb_f32,
                    cur_rgb_f32,
                    step,
                    full_mse,
                    output_dir,
                    true_center=INITIAL_PARAMS[:3],
                    true_radius=INITIAL_PARAMS[3],
                    cur_center=curr_params[:3],
                    cur_radius=curr_params[3],
                )
            )

        if step % LOG_EVERY == 0 or step == 1:
            full = f"   full-image {full_mse:.5e}" if full_mse is not None else ""
            print(
                f"Step {step:>5} / {MAX_STEPS}   batch loss {loss:.5e}{full}   "
                f"|grad| {float(np.linalg.norm(grad_mean)):.3e}"
            )

        # uniforms.iTime = uniforms.iTime + 0.01

        # Stop on the full-image MSE — the batch loss is a noisy estimate of it
        # and can dip below the threshold by luck of the draw.
        if full_mse is not None and full_mse < EPS_MSE:
            print(f"Full-image MSE below threshold at step {step}, stopping.")
            break

    print(f"\nFinal params:")
    print(f"  center = {curr_params[:3]}  (true: {INITIAL_PARAMS[:3]})")
    print(f"  radius = {curr_params[3]:.4f}  (true: {float(INITIAL_PARAMS[3]):.4f})")

    # ── Render final candidate ────────────────────────────────────────────────
    final_rgb_f32 = render_image(module, uv_buf, uniforms, curr_params)
    Image.fromarray(to_u8(final_rgb_f32)).save(str(output_dir / "optimize_final.png"))
    print("  → optimize_final.png")
    final_mse = np.sum((final_rgb_f32 - ref_rgb_f32) ** 2, axis=2).mean()
    print(f"  final full-image MSE: {final_mse:.6e}")

    # ── Trace export (CSV + plots) ────────────────────────────────────────────
    print()
    trace.write_all(output_dir)

    video_path = output_dir / "optimize.mp4"
    iio.imwrite(
        str(video_path), np.stack(video_frames), fps=15, codec="libx264", quality=8
    )
    print(f"\n  → {video_path.name}  ({len(video_frames)} frames @ 15 fps)")
    print(f"\nAll outputs in: {output_dir}")


if __name__ == "__main__":
    main()
