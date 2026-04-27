"""
Parameter optimisation via Slang backward-mode autodiff.
===============================================================

"""

from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import slangpy as spy
import imageio.v3 as iio
from PIL import Image, ImageDraw

from common.DeviceUtils import create_spy_device


# ── Hyperparameters ───────────────────────────────────────────────────────────

WIDTH, HEIGHT = 256, 256
MAX_STEPS = 200
LR = 0.1
EPS_MSE = 1e-6

INITIAL_PARAMS = np.array(
    [0.429043, 0.511664, 0.743125, 0.886227, 0.247708], dtype=np.float32
)

# Offset range for random initialisation around the true params
INITIAL_OFFSET = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

# Random seed for reproducibility
RNG_SEED = 47


# ── Helpers ───────────────────────────────────────────────────────────────────
@dataclass
class ShadertoyParams:
    iTime: float
    iResolution: np.ndarray  # shape (3,) float32
    iFrame: int
    iMouse: np.ndarray  # shape (4,) float32


def build_uv_buffer(device, module, height: int, width: int) -> spy.NDBuffer:
    """Create an (H, W, 2) UV grid: (0,0)=top-left … (1,1)=bottom-right."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(1.0, 0.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(uv_np)
    return buf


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
    Returns (mse, grads) where:
      - mse        : float32 array with squared error for each pixel
      - grads      : (H, W, 5) float32 array with gradients for (c1..c5) per pixel

    ref_np is expected as float32 (H, W, 3) unclipped.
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
        float(uniforms.iTime),
        int(uniforms.iFrame),
        uniforms.iMouse.tolist(),
        params.tolist(),
        ref_buf,
        _result=np.ndarray,
    )

    grads = module.perPixelGradient(
        uv_buf,
        uniforms.iResolution.tolist(),
        float(uniforms.iTime),
        int(uniforms.iFrame),
        uniforms.iMouse.tolist(),
        params.tolist(),
        ref_buf,
        _result=np.ndarray,
    )

    # flatten the 3x2 gradient matrix into a (H, W, 5) array for easier handling in Python
    grads_flat = np.zeros((grads.shape[0], grads.shape[1], 5), dtype=np.float32)
    grads_flat[..., 0] = grads[..., 0, 0]  # grad for c1
    grads_flat[..., 1] = grads[..., 0, 1]  # grad for c2
    grads_flat[..., 2] = grads[..., 1, 0]  # grad for c3
    grads_flat[..., 3] = grads[..., 1, 1]  # grad for c4
    grads_flat[..., 4] = grads[
        ..., 2, 0
    ]  # grad for c5 (last element grads[..., 2, 1] is unused)
    assert grads[..., 2, 1].max() == 0.0 and grads[..., 2, 1].min() == 0.0, (
        "Expected unused gradient component to be zero"
    )
    return mse, grads_flat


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
    true_params: np.ndarray,
    cur_params: np.ndarray,
) -> np.ndarray:
    """
    Save reference | current side by side with param captions.  Returns the
    composed RGB uint8 array (for video assembly).

    ref_img and cur_img are expected as float32 (H, W, 3) unclipped RGB arrays.
    """
    h, w, _ = ref_img.shape
    label_h = 58  # enough for 4 lines of text
    canvas = Image.new("RGB", (w * 2, h + label_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    ref_img_u8 = (np.clip(ref_img, 0.0, 1.0) * 255.0).astype(np.uint8)
    cur_img_u8 = (np.clip(cur_img, 0.0, 1.0) * 255.0).astype(np.uint8)
    canvas.paste(Image.fromarray(ref_img_u8), (0, label_h))
    canvas.paste(Image.fromarray(cur_img_u8), (w, label_h))

    _draw_lines(
        draw,
        4,
        4,
        [
            "Reference (true)",
            f"c ({true_params[0]:+.3f}, {true_params[1]:+.3f}, {true_params[2]:+.3f}, {true_params[3]:+.3f}, {true_params[4]:+.3f})",
        ],
    )

    _draw_lines(
        draw,
        w + 4,
        4,
        [
            f"Step {step:02d}   MSE {mse:.5f}",
            f"c ({cur_params[0]:+.3f}, {cur_params[1]:+.3f}, {cur_params[2]:+.3f}, {cur_params[3]:+.3f}, {cur_params[4]:+.3f})",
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
        sample_dir.parent.parent / "output" / "AutoDiff" / "lt2GRD_differentiable"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    module = spy.Module.load_from_file(
        device, (sample_dir / "lt2GRD_differentiable.slang").as_posix()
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
    ref_rgb_u8 = np.clip(ref_rgb_f32, 0.0, 1.0) * 255.0
    Image.fromarray(ref_rgb_u8.astype(np.uint8)).save(
        str(output_dir / "optimize_reference.png")
    )
    print(f"  → optimize_reference.png")

    # ── Random initialisation ─────────────────────────────────────────────────
    rng = np.random.default_rng(RNG_SEED)
    curr_params = INITIAL_PARAMS + rng.uniform(-INITIAL_OFFSET, INITIAL_OFFSET).astype(
        np.float32
    )
    print(f"Initial params:")
    print(f"  c1..5 = {curr_params}  (true: {INITIAL_PARAMS})")

    # ── Render initial image ────────────────────────────────────────────────────
    print("Rendering initial image …")
    cur_rgb_f32 = render_image(module, uv_buf, uniforms, curr_params)
    cur_rgb_u8 = np.clip(cur_rgb_f32, 0.0, 1.0) * 255.0
    Image.fromarray(cur_rgb_u8.astype(np.uint8)).save(
        str(output_dir / "optimize_initial.png")
    )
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
    grad_mag = np.linalg.norm(grad, axis=2)
    grad_mag_uint8 = (np.clip(grad_mag, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(grad_mag_uint8).save(
        str(output_dir / "optimize_initial_gradients_magnitude.png")
    )
    print(f"  → optimize_initial_gradients_magnitude.png")

    # ── Optimization loop ───────────────────────────────────────────────────────
    print("Starting optimization loop …")
    video_frames = []
    loss_history = []
    for step in range(1, MAX_STEPS + 1):
        print(f"Step {step:02d} / {MAX_STEPS}")

        ref_rgb_f32 = render_image(module, uv_buf, uniforms, INITIAL_PARAMS)

        # Render current image
        cur_rgb_f32 = render_image(module, uv_buf, uniforms, curr_params)

        # Compute MSE and gradients for current params
        mse, grad = compute_mse_and_gradients(
            device, module, uv_buf, uniforms, curr_params, ref_rgb_f32
        )
        loss = mse.mean()
        loss_history.append(loss)

        grad_mean = grad.mean(axis=(0, 1))

        # Update params with a simple gradient descent step
        curr_params -= LR * grad_mean

        # Save side-by-side comparison with captions
        frame_rgb = save_side_by_side(
            ref_rgb_f32,
            cur_rgb_f32,
            step,
            loss,
            output_dir,
            true_params=INITIAL_PARAMS,
            cur_params=curr_params,
        )
        video_frames.append(frame_rgb)

        print(f"  Loss: {loss:.5f}")

        # uniforms.iTime = uniforms.iTime + 0.01

        if loss < EPS_MSE:
            print("Loss below threshold, stopping optimization.")
            break

    print(f"\nFinal params:")
    print(f"  c1..5 = {curr_params}  (true: {INITIAL_PARAMS})")

    video_path = output_dir / "optimize.mp4"
    iio.imwrite(
        str(video_path), np.stack(video_frames), fps=15, codec="libx264", quality=8
    )
    print(f"\n  → {video_path.name}  ({len(video_frames)} frames @ 15 fps)")
    print(f"\nAll outputs in: {output_dir}")

    # Plot the loss over time
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.title("Optimization Loss")
    plt.xlabel("Step")
    plt.ylabel("MSE")
    plt.savefig(output_dir / "loss.png")
    plt.close()
    print(f"  → loss.png")


if __name__ == "__main__":
    main()
