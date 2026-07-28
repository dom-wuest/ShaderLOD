"""
End-to-end MLP training for the Xds3zN shadertoy via Slang backward-mode autodiff.
===============================================================================

Instead of fitting the 4 analytic sphere parameters (as in Xds3zN_differentiable.py),
this sample trains a small MLP to replace sdSphere end-to-end:
  loss = MSE( render_with_MLP(frame) , render_with_true_params(frame) )

The MLP and Adam optimizer are the same CoopVec-based infrastructure used by
the TrainingLoop sample, but there is no dataset buffer – gradients are accumulated
directly from the rendered image via bwd_diff.

Each training step evaluates that loss on BATCH_SHAPE randomly chosen pixels rather
than the whole frame, so training cost is independent of render resolution. The
reference image is bound as a texture and each thread looks up its own pixel; the
px→uv mapping in E2ETrainStep must therefore stay in sync with build_uv_buffer.
Evaluation and the output images still use the full WIDTH x HEIGHT grid.

Two properties of the learned surrogate worth knowing before you use the weights
for anything:

* **It is only valid inside the cull box.**  mapMLP keeps the scene's fixed,
  no_diff bounding volume — centre (-2.0, 0.3, 0.25), half-extents (0.3, 0.3, 1.0).
  The MLP is therefore only ever *evaluated*, and only ever receives gradient, at
  march positions inside that box.  Outside it the learned SDF is unconstrained.
* **Its fourth input is constant.**  MLP_FAN_IN is 4 (float3 p, float radius), but
  the radius fed in is TRUE_PARAMS[3] on every single sample, so only three
  dimensions carry information and the surrogate is valid at that radius alone.
  Training radius-dependence would need the reference re-rendered at varying radii.

To adapt this to a different shadertoy, change:
  SLANG_FILE   – path to the shader (must expose E2ETrainStep / renderImageMLP / renderImage)
  MLP_FAN_IN   – number of floats fed into the target function (= MLP inputs)
  MLP_FAN_OUT  – number of floats the target function produces (= MLP outputs)
  TRUE_PARAMS  – ground-truth parameters used to render the reference image
  uniforms     – shadertoy uniforms (iTime, iResolution, iFrame, iMouse)

TRUE_PARAMS is threaded into the MLP path as well as the reference render, so the
two cannot drift apart.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy
import imageio.v3 as iio
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw
from slangpy.experimental.gridarg import grid

# Importing these modules causes create_spy_device to auto-add their shader dirs.
from rtxns.NeuralModules import (
    TrainableMLP,
    NoneAct,
    SigmoidAct,
    ExponentialAct,
    LeakyReLUAct,
)

from common.DeviceUtils import create_spy_device

# Shared chart chrome, so this sample's loss plot matches the others in this dir.
from optimize_trace import (
    C_MUTED,
    C_SURFACE,
    SERIES_COLORS,
    _panel_title,
    _style_axes,
    _use_log_scale,
)

# ── Shadertoy / shader configuration ─────────────────────────────────────────

SLANG_FILE = Path(__file__).parent / "Xds3zN_e2e.slang"

# MLP input/output dimensions – must match MLP_FAN_IN/OUT in the slang file.
MLP_FAN_IN = 4  # float3 pos, float radius  (input to sdSphere)
MLP_FAN_OUT = 1  # float distance  (output of sdSphere)

# Ground-truth analytic parameters used to render the reference image.
TRUE_PARAMS = np.array([-2.0, 0.25, 0.0, 0.25], dtype=np.float32)

# ── Training hyperparameters ──────────────────────────────────────────────────

WIDTH, HEIGHT = 1024, 1024
MAX_STEPS = 20_000
LR = 0.0008
GRAD_SCALE = 128.0  # loss scaling for fp16 numerical stability
EPS_MSE = 1e-5  # early-stop threshold

# Each training step backpropagates through this many randomly chosen pixels of the
# reference grid instead of the whole image, which decouples training cost from
# render resolution. Evaluation still uses the full WIDTH x HEIGHT image.
BATCH_SHAPE = (256, 256)  # 65536 samples/step
RNG_SEED = 12345

# How often to render the full frame, measure the real MSE, and log. Every step
# would defeat the point of batching — the full render is the expensive part.
LOG_EVERY = 50

# Training-progress frames are held in memory until the video is written at the end.
VIDEO_DOWNSCALE = 2


# MLP architecture
MLP_HIDDEN_LAYERS = 1
MLP_HIDDEN_WIDTH = 32

# ── Helpers ───────────────────────────────────────────────────────────────────


@dataclass
class ShadertoyParams:
    iTime: float
    iResolution: np.ndarray  # shape (3,) float32
    iFrame: int
    iMouse: np.ndarray  # shape (4,) float32


def build_uv_buffer(device, module, height: int, width: int) -> spy.NDBuffer:
    """(H, W) NDBuffer of float2 UV coordinates, (0,0)=top-left … (1,1)=bottom-right."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(1.0, 0.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(uv_np)
    return buf


def render_reference(
    module, uv_buf, uniforms: ShadertoyParams, params: np.ndarray
) -> np.ndarray:
    """Return float32 (H, W, 3) unclipped RGB using the analytic calcIrradiance."""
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


def render_mlp(
    module,
    render_fn,
    uv_buf,
    uniforms: ShadertoyParams,
    params: np.ndarray,
    mlp: TrainableMLP,
) -> np.ndarray:
    """Return float32 (H, W, 3) unclipped RGB rendered with the current MLP weights.

    params drives the parts of the scene the MLP does not replace (the sphere's
    placement), so it must be the same vector the reference was rendered with.
    """
    rgba = render_fn(
        uv_buf,
        uniforms.iResolution.tolist(),
        float(uniforms.iTime),
        int(uniforms.iFrame),
        uniforms.iMouse.tolist(),
        params.tolist(),
        mlp.get_this(),
        _result=np.ndarray,
    )
    return rgba[..., :3].astype(np.float32)


def _draw_lines(draw, x, y, lines, fill=(220, 220, 220), spacing=13):
    for i, line in enumerate(lines):
        draw.text((x, y + i * spacing), line, fill=fill)


def save_side_by_side(
    ref_img, cur_img, step, mse, output_dir, cur_params_repr
) -> np.ndarray:
    h, w, _ = ref_img.shape
    label_h = 44
    canvas = Image.new("RGB", (w * 2, h + label_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    def to_u8(img):
        return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)

    canvas.paste(Image.fromarray(to_u8(ref_img)), (0, label_h))
    canvas.paste(Image.fromarray(to_u8(cur_img)), (w, label_h))
    _draw_lines(draw, 4, 4, ["Reference (true params)"])
    _draw_lines(
        draw, w + 4, 4, [f"MLP  step {step:04d}   MSE {mse:.5f}", cur_params_repr]
    )
    # Downscale before the caller accumulates these: at full resolution a whole run's
    # worth of frames is several GB resident, and np.stack later doubles it.
    canvas = canvas.resize(
        (canvas.width // VIDEO_DOWNSCALE, canvas.height // VIDEO_DOWNSCALE),
        Image.BILINEAR,
    )
    return np.array(canvas)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output" / "AutoDiff" / "Xds3zN_e2e"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Device & module ───────────────────────────────────────────────────────
    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
        enable_compilation_reports=True,
    )
    module = spy.Module.load_from_file(device, SLANG_FILE.as_posix())

    # ── MLP ───────────────────────────────────────────────────────────────────
    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=MLP_HIDDEN_LAYERS,
        input_width=MLP_FAN_IN,
        hidden_width=MLP_HIDDEN_WIDTH,
        output_width=MLP_FAN_OUT,
        hidden_act=LeakyReLUAct(),
        output_act=NoneAct(),
    )
    print(f"MLP type: {mlp.type_name}")
    print(f"Total parameters: {mlp.param_buffer.shape}")

    # Specialise the generic Slang functions with the concrete MLP type.
    e2e_train_fn = module[f"E2ETrainStep<{mlp.type_name}>"]
    render_mlp_fn = module[f"renderImageMLP<{mlp.type_name}>"]

    # ── Optimizer state (mirrors training_loop/training.py) ──────────────────
    param_buf = mlp.param_buffer  # RWByteAddressBuffer (half, CoopVec layout)
    grad_buf = mlp.grad_buffer  # gradient accumulation buffer (same layout)
    param_float = module.ConvertToFloat(param_buf)  # float32 master copy

    num_params = int(np.prod(np.array(param_buf.shape.as_list())))
    moments1 = spy.NDBuffer.zeros_like(param_float)
    moments2 = spy.NDBuffer.zeros_like(param_float)
    optimizer_step = 1

    # ── Uniforms & UV grid ───────────────────────────────────────────────────
    uniforms = ShadertoyParams(
        iTime=38.0,
        iResolution=np.array([WIDTH, HEIGHT, 0], dtype=np.float32),
        iFrame=32,
        iMouse=np.array([0, 0, 0, 0], dtype=np.float32),
    )
    uv_buf = build_uv_buffer(device, module, HEIGHT, WIDTH)

    # ── Reference image ───────────────────────────────────────────────────────
    print("Rendering reference image …")
    ref_rgb_f32 = render_reference(module, uv_buf, uniforms, TRUE_PARAMS)
    Image.fromarray((np.clip(ref_rgb_f32, 0, 1) * 255).astype(np.uint8)).save(
        str(output_dir / "reference.png")
    )
    print("  → reference.png")

    # Bind the reference as a texture so E2ETrainStep can look up an arbitrary pixel
    # itself. Texture2D<float4> needs 4 channels, so pad with an opaque alpha.
    ref_rgba = np.concatenate(
        [ref_rgb_f32, np.ones((HEIGHT, WIDTH, 1), dtype=np.float32)], axis=2
    )
    ref_tex = device.create_texture(
        width=WIDTH,
        height=HEIGHT,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=ref_rgba,
    )

    # One RNG state per sample, persisted across dispatches via `inout`, so each step
    # draws fresh pixels with no per-step upload.
    seeds = np.random.PCG64(seed=RNG_SEED).random_raw(BATCH_SHAPE).astype(np.uint32)
    rng = module.RNG(seeds)

    # ── Initial MLP render ────────────────────────────────────────────────────
    print("Rendering initial MLP image …")
    cur_rgb_f32 = render_mlp(module, render_mlp_fn, uv_buf, uniforms, TRUE_PARAMS, mlp)
    Image.fromarray((np.clip(cur_rgb_f32, 0, 1) * 255).astype(np.uint8)).save(
        str(output_dir / "initial.png")
    )
    print("  → initial.png")

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"Starting end-to-end training ({MAX_STEPS} steps) …")
    LOSS_SCALE = GRAD_SCALE / math.prod(BATCH_SHAPE)

    video_frames = []
    loss_history = []

    current_best_mse = float("inf")
    current_best_model_dict: dict | None = None
    current_best_step = -1

    for step in range(1, MAX_STEPS + 1):
        # 1) Zero gradient buffer before accumulating a new frame.
        grad_buf.clear()

        # 2) Accumulate per-sample weight gradients via bwd_diff.
        #    Dispatches BATCH_SHAPE threads – each picks its own random pixel.
        e2e_train_fn(
            rng,
            uniforms.iResolution.tolist(),
            float(uniforms.iTime),
            int(uniforms.iFrame),
            uniforms.iMouse.tolist(),
            TRUE_PARAMS.tolist(),
            mlp.get_this(),
            ref_tex,
            float(LOSS_SCALE),
        )

        # 2b) Gradient norm, for the log only.  Must be read here: OptimizerStep
        #     zeroes grad_buf as it consumes it.  Gated on the logging interval
        #     because the readback stalls on the GPU.
        grad_norm = None
        if step % LOG_EVERY == 0 or step == 1:
            grads = grad_buf.to_numpy().astype(np.float32)
            # Undo the fp16 loss scaling so the number is the true gradient scale.
            grad_norm = float(np.linalg.norm(grads) / GRAD_SCALE)

        # 3) Adam update for every weight element.
        module.OptimizerStep(
            moments1,
            moments2,
            param_float,
            param_buf,
            grad_buf,
            idx=grid((num_params,)),
            learningRate=float(LR),
            gradScale=float(GRAD_SCALE),
            iteration=optimizer_step,
        )
        optimizer_step += 1

        # 4) Visualise / log every N steps.
        if step % LOG_EVERY == 0 or step == 1:
            cur_rgb_f32 = render_mlp(
                module, render_mlp_fn, uv_buf, uniforms, TRUE_PARAMS, mlp
            )
            # Same convention as perPixelLossMLP, which returns dot(diff, diff):
            # a per-pixel sum over the three channels, averaged over pixels.
            # Averaging over channels too would report a third of the loss that is
            # actually being minimised, and would not be comparable with
            # Xds3zN_differentiable.py.
            mse = float(np.sum((cur_rgb_f32 - ref_rgb_f32) ** 2, axis=2).mean())
            loss_history.append((step, mse, grad_norm))
            if mse < current_best_mse:
                current_best_mse = mse
                current_best_model_dict = mlp.serialize()
                current_best_step = step
                print(f"  → New best model at step {step} with MSE {mse:.6f}")
            frame = save_side_by_side(
                ref_rgb_f32,
                cur_rgb_f32,
                step,
                mse,
                output_dir,
                f"lr={LR}  hidden={MLP_HIDDEN_LAYERS}x{MLP_HIDDEN_WIDTH}",
            )
            video_frames.append(frame)
            print(
                f"  step {step:5d}/{MAX_STEPS}   MSE {mse:.6e}   |grad| {grad_norm:.3e}"
            )

            if mse < EPS_MSE:
                print("Loss below threshold – stopping early.")
                break

    print("\nTraining complete.")

    # ── Serialize best model ───────────────────────────────────────────────
    if current_best_model_dict is not None:
        best_model_json_path = output_dir / "e2e-weights.json"
        with open(best_model_json_path, "w", encoding="utf-8") as f:
            json.dump(current_best_model_dict, f, indent=4)
        print(f"  → e2e-weights.json")
        print(
            f"    (best model from step {current_best_step} with MSE {current_best_mse:.6f})"
        )

    # ── Serialize trained model ───────────────────────────────────────────────
    model_dict = mlp.serialize()
    model_json_path = output_dir / "e2e-weights-end.json"
    with open(model_json_path, "w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=4)
    print(f"  → e2e-weights-end.json")

    # ── Save final MLP render ─────────────────────────────────────────────────
    cur_rgb_f32 = render_mlp(module, render_mlp_fn, uv_buf, uniforms, TRUE_PARAMS, mlp)
    Image.fromarray((np.clip(cur_rgb_f32, 0, 1) * 255).astype(np.uint8)).save(
        str(output_dir / "final.png")
    )
    print("  → final.png")

    # ── Video ─────────────────────────────────────────────────────────────────
    if video_frames:
        video_path = output_dir / "training.mp4"
        iio.imwrite(
            str(video_path),
            np.stack(video_frames),
            fps=15,
            codec="libx264",
            quality=8,
        )
        print(f"  → {video_path.name}  ({len(video_frames)} frames @ 15 fps)")

    # ── Loss plot ─────────────────────────────────────────────────────────────
    # Chart chrome is shared with the other AutoDiff samples so the figures read as
    # one set.  OptimizationTrace itself does not fit here: it is built around a
    # small parameter vector with a known ground truth, and an MLP has neither.
    if loss_history:
        steps, losses, _ = zip(*loss_history)
        fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor=C_SURFACE)
        _style_axes(ax)
        ax.plot(steps, losses, color=SERIES_COLORS[0], linewidth=2.0)
        if _use_log_scale(list(losses) + [EPS_MSE]):
            ax.set_yscale("log")
        ax.axhline(EPS_MSE, color=C_MUTED, linewidth=1.0, linestyle="--")
        ax.annotate(
            f"convergence threshold  {EPS_MSE:.0e}",
            xy=(steps[0], EPS_MSE),
            xytext=(0, 4),
            textcoords="offset points",
            color=C_MUTED,
            fontsize=8,
        )
        _panel_title(ax, "E2E MLP training loss (full-image MSE vs. reference)")
        ax.set_xlabel("training step", color=C_MUTED, fontsize=9)
        ax.set_ylabel("MSE", color=C_MUTED, fontsize=9)
        fig.tight_layout()
        fig.savefig(output_dir / "loss.png", dpi=150)
        plt.close(fig)
        print("  → loss.png")

    # Loss csv
    if loss_history:
        import csv

        csv_path = output_dir / "loss_history.csv"
        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["step", "mse", "grad_norm"])
            writer.writerows(loss_history)
        print(f"  → {csv_path.name}")

    print(f"\nAll outputs in: {output_dir}")


if __name__ == "__main__":
    main()
