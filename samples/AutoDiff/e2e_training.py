"""Generic end-to-end MLP training for any shadertoy via Slang backward-mode autodiff.

Workflow
--------
1. Run ``tools/generate_differentiable_shader.py`` to produce a persistent
   differentiable .slang file (edit it if the automated conversion needs fixes).
2. Run this script to train an MLP against the reference render:

    python samples/AutoDiff/e2e_training.py \\
        --shader  slangtoys/lt2GRD/renderpass_0.slang \\
        --diff    output/lt2GRD/calcIrradiance/differentiable.slang \\
        --target  calcIrradiance \\
        --fan-in  3 \\
        --fan-out 3

The reference image is rendered from the **original unmodified shader** via the
SlangPy compute path.  The differentiable shader is only used during training.

All outputs (reference, initial/final renders, loss plot, video, weights) are
written to ``output/<shader_dir>/<target>/training/``.
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import slangpy as spy
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw
from slangpy.experimental.gridarg import grid

from rtxns.NeuralModules import TrainableMLP, LeakyReLUAct, NoneAct

from common.DeviceUtils import create_spy_device
from shader_parsing.generator import ShaderVariantGenerator


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generic E2E MLP training for a slangtoy target function.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--shader",
        required=True,
        metavar="PATH",
        help="Path to the original renderpass .slang file (for reference rendering).",
    )
    p.add_argument(
        "--diff",
        required=True,
        metavar="PATH",
        help="Path to the generated differentiable .slang file.",
    )
    p.add_argument(
        "--target",
        required=True,
        metavar="FUNC",
        help="Name of the target function (used for output directory naming).",
    )
    p.add_argument(
        "--fan-in",
        type=int,
        default=None,
        metavar="N",
        help="MLP input width.  Auto-detected from #define MLP_FAN_IN if omitted.",
    )
    p.add_argument(
        "--fan-out",
        type=int,
        default=None,
        metavar="N",
        help="MLP output width.  Auto-detected from #define MLP_FAN_OUT if omitted.",
    )
    p.add_argument("--width", type=int, default=256, metavar="N")
    p.add_argument("--height", type=int, default=256, metavar="N")
    p.add_argument(
        "--time",
        type=float,
        default=0.0,
        metavar="T",
        help="iTime uniform for rendering.",
    )
    p.add_argument(
        "--frame",
        type=int,
        default=0,
        metavar="N",
        help="iFrame uniform for rendering.",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=10_000,
        metavar="N",
        help="Maximum training steps (default: 10 000).",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="Adam learning rate (default: 1e-3).",
    )
    p.add_argument(
        "--grad-scale",
        type=float,
        default=128.0,
        metavar="S",
        help="Loss scale for fp16 stability (default: 128).",
    )
    p.add_argument("--hidden-layers", type=int, default=1, metavar="N")
    p.add_argument("--hidden-width", type=int, default=32, metavar="N")
    p.add_argument(
        "--eps-mse",
        type=float,
        default=1e-5,
        metavar="E",
        help="Early-stop MSE threshold (default: 1e-5).",
    )
    p.add_argument(
        "--log-interval",
        type=int,
        default=50,
        metavar="N",
        help="Render + log every N steps (default: 50).",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Output directory.  Defaults to output/<shader_dir>/<target>/training/.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_defines(slang_path: Path) -> dict[str, int]:
    """Extract #define NAME VALUE lines from a Slang source file."""
    text = slang_path.read_text(encoding="utf-8")
    defines = {}
    for m in re.finditer(r"#define\s+(\w+)\s+(\d+)", text):
        defines[m.group(1)] = int(m.group(2))
    return defines


def _build_uv_buffer(
    device: spy.Device, module, height: int, width: int
) -> spy.NDBuffer:
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(1.0, 0.0, height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    buf = spy.NDBuffer(device, module.float2.as_struct(), shape=(height, width))
    buf.copy_from_numpy(uv_np)
    return buf


def _to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def _save_png(img: np.ndarray, path: Path) -> None:
    Image.fromarray(_to_u8(img[..., :3])).save(str(path))


@dataclass
class Uniforms:
    iTime: float
    iFrame: int
    width: int
    height: int

    def resolution(self) -> list[float]:
        return [float(self.width), float(self.height), 1.0]

    def mouse(self) -> list[float]:
        return [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Reference rendering (original unmodified shader via compute variant)
# ---------------------------------------------------------------------------


def render_reference(
    shader_path: Path,
    uniforms: Uniforms,
    output_dir: Path,
) -> np.ndarray:
    """Render a reference image from the original shader and return float32 (H,W,4)."""
    gen_dir = output_dir / "ref_compute"
    gen_dir.mkdir(parents=True, exist_ok=True)
    compute_path = gen_dir / "renderpass_compute.slang"

    generator = ShaderVariantGenerator()
    generator.generate_slangpy_compute(shader_path, compute_path)

    device = create_spy_device(
        include_paths=[shader_path.parent, gen_dir],
        enable_debug_layers=False,
    )
    module = spy.Module.load_from_file(device, compute_path.as_posix())
    render_fn = module["renderImage"]

    xs = np.linspace(0.0, 1.0, uniforms.width, dtype=np.float32)
    ys = np.linspace(1.0, 0.0, uniforms.height, dtype=np.float32)
    uv_np = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), axis=2)
    uv_buf = spy.NDBuffer(
        device, module.float2.as_struct(), shape=(uniforms.height, uniforms.width)
    )
    uv_buf.copy_from_numpy(uv_np)

    rgba = render_fn(
        uv_buf,
        uniforms.resolution(),
        float(uniforms.iTime),
        int(uniforms.iFrame),
        uniforms.mouse(),
        _result=np.ndarray,
    )
    return rgba.astype(np.float32)


# ---------------------------------------------------------------------------
# Side-by-side comparison frame
# ---------------------------------------------------------------------------


def _make_comparison_frame(
    ref: np.ndarray,
    cur: np.ndarray,
    step: int,
    mse: float,
    label: str,
) -> np.ndarray:
    h, w = ref.shape[:2]
    label_h = 44
    canvas = Image.new("RGB", (w * 2, h + label_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(_to_u8(ref)), (0, label_h))
    canvas.paste(Image.fromarray(_to_u8(cur)), (w, label_h))
    draw.text((4, 4), "Reference", fill=(220, 220, 220))
    draw.text((w + 4, 4), f"MLP  step {step:05d}   MSE {mse:.5f}", fill=(220, 220, 220))
    draw.text((w + 4, 17), label, fill=(160, 160, 160))
    return np.array(canvas)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    diff_path: Path,
    fan_in: int,
    fan_out: int,
    uniforms: Uniforms,
    ref_rgb: np.ndarray,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    boilerplate_dir = Path(__file__).parent  # samples/AutoDiff/

    device = create_spy_device(
        include_paths=[diff_path.parent, boilerplate_dir],
        enable_debug_layers=False,
    )
    module = spy.Module.load_from_file(device, diff_path.as_posix())

    # Build MLP
    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=args.hidden_layers,
        input_width=fan_in,
        hidden_width=args.hidden_width,
        output_width=fan_out,
        hidden_act=LeakyReLUAct(),
        output_act=NoneAct(),
    )
    print(f"MLP type       : {mlp.type_name}")
    print(f"Total params   : {mlp.param_buffer.shape}")
    print()

    # Specialise generic Slang functions with the concrete MLP type
    e2e_train_fn = module[f"E2ETrainStep<{mlp.type_name}>"]
    render_fn = module[f"renderImage<{mlp.type_name}>"]

    # Optimizer state
    param_buf = mlp.param_buffer
    grad_buf = mlp.grad_buffer
    param_float = module.ConvertToFloat(param_buf)
    num_params = int(np.prod(np.array(param_buf.shape.as_list())))
    moments1 = spy.NDBuffer.zeros_like(param_float)
    moments2 = spy.NDBuffer.zeros_like(param_float)
    optimizer_step = 1

    # UV buffer and GPU reference
    uv_buf = _build_uv_buffer(device, module, uniforms.height, uniforms.width)
    ref_gpu = spy.NDBuffer(
        device, module.float3.as_struct(), shape=(uniforms.height, uniforms.width)
    )
    ref_gpu.copy_from_numpy(ref_rgb[..., :3].astype(np.float32))

    loss_scale = args.grad_scale / (uniforms.width * uniforms.height)
    res = uniforms.resolution()
    mouse = uniforms.mouse()

    def _render_mlp() -> np.ndarray:
        rgba = render_fn(
            uv_buf,
            res,
            float(uniforms.iTime),
            int(uniforms.iFrame),
            mouse,
            mlp.get_this(),
            _result=np.ndarray,
        )
        return rgba[..., :3].astype(np.float32)

    # Initial render
    cur_rgb = _render_mlp()
    _save_png(
        cur_rgb[..., np.newaxis].squeeze() if cur_rgb.ndim == 2 else cur_rgb,
        output_dir / "initial.png",
    )
    print("  → initial.png")

    video_frames: list[np.ndarray] = []
    loss_history: list[tuple[int, float]] = []
    label = (
        f"lr={args.lr}  layers={args.hidden_layers}×{args.hidden_width}"
        f"  fan={fan_in}→{fan_out}"
    )

    print(f"Starting training ({args.steps} steps) …")

    for step in range(1, args.steps + 1):
        grad_buf.clear()

        e2e_train_fn(
            uv_buf,
            res,
            float(uniforms.iTime),
            int(uniforms.iFrame),
            mouse,
            mlp.get_this(),
            ref_gpu,
            float(loss_scale),
        )

        module.OptimizerStep(
            moments1,
            moments2,
            param_float,
            param_buf,
            grad_buf,
            idx=grid((num_params,)),
            learningRate=float(args.lr),
            gradScale=float(args.grad_scale),
            iteration=optimizer_step,
        )
        optimizer_step += 1

        if step % args.log_interval == 0 or step == 1:
            cur_rgb = _render_mlp()
            mse = float(np.mean((cur_rgb - ref_rgb[..., :3]) ** 2))
            loss_history.append((step, mse))
            frame = _make_comparison_frame(ref_rgb[..., :3], cur_rgb, step, mse, label)
            video_frames.append(frame)
            print(f"  step {step:5d}/{args.steps}   MSE {mse:.6f}")

            if mse < args.eps_mse:
                print("  Loss below threshold — stopping early.")
                break

    print("\nTraining complete.")

    # Final render
    cur_rgb = _render_mlp()
    _save_png(cur_rgb, output_dir / "final.png")
    print("  → final.png")

    # Weights
    weights_path = output_dir / "weights.json"
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(mlp.serialize(), f, indent=4)
    print("  → weights.json")

    # Video
    if video_frames:
        video_path = output_dir / "training.mp4"
        iio.imwrite(
            str(video_path),
            np.stack(video_frames),
            fps=15,
            codec="libx264",
            quality=8,
        )
        print(f"  → training.mp4  ({len(video_frames)} frames @ 15 fps)")

    # Loss plot
    if loss_history:
        steps_, losses = zip(*loss_history)
        plt.figure(figsize=(10, 5))
        plt.plot(steps_, losses)
        plt.yscale("log")
        plt.title(f"E2E MLP Training Loss (image MSE) — {args.target}")
        plt.xlabel("Step")
        plt.ylabel("MSE")
        plt.tight_layout()
        plt.savefig(output_dir / "loss.png")
        plt.close()
        print("  → loss.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    shader_path = Path(args.shader).resolve()
    diff_path = Path(args.diff).resolve()

    if not shader_path.exists():
        sys.exit(f"ERROR: original shader not found: {shader_path}")
    if not diff_path.exists():
        sys.exit(
            f"ERROR: differentiable shader not found: {diff_path}\n"
            "Run tools/generate_differentiable_shader.py first."
        )

    # Auto-detect fan_in / fan_out from #define in the generated file
    defines = _read_defines(diff_path)
    fan_in = args.fan_in if args.fan_in is not None else defines.get("MLP_FAN_IN")
    fan_out = args.fan_out if args.fan_out is not None else defines.get("MLP_FAN_OUT")
    if fan_in is None or fan_out is None:
        sys.exit(
            "ERROR: Could not determine MLP dimensions.\n"
            "Pass --fan-in and --fan-out explicitly, or ensure the generated "
            "shader contains #define MLP_FAN_IN / MLP_FAN_OUT."
        )

    # Output directory
    if args.output is not None:
        output_dir = Path(args.output).resolve()
    else:
        shader_dir_name = shader_path.parent.name
        output_dir = (
            Path(__file__).parent.parent.parent
            / "output"
            / shader_dir_name
            / args.target
            / "training"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    uniforms = Uniforms(
        iTime=args.time,
        iFrame=args.frame,
        width=args.width,
        height=args.height,
    )

    print(f"Shader          : {shader_path}")
    print(f"Differentiable  : {diff_path}")
    print(f"Target function : {args.target}")
    print(f"MLP_FAN_IN      : {fan_in}")
    print(f"MLP_FAN_OUT     : {fan_out}")
    print(f"Resolution      : {args.width}×{args.height}")
    print(f"iTime / iFrame  : {args.time} / {args.frame}")
    print(f"Output          : {output_dir}")
    print()

    # Reference render from original shader
    print("Rendering reference image …")
    ref_rgba = render_reference(shader_path, uniforms, output_dir)
    _save_png(ref_rgba, output_dir / "reference.png")
    print("  → reference.png")
    print()

    # Train
    train(diff_path, fan_in, fan_out, uniforms, ref_rgba, output_dir, args)

    print(f"\nAll outputs in: {output_dir}")


if __name__ == "__main__":
    main()
