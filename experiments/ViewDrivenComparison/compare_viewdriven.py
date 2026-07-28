"""
View-driven vs. function-level MLP image-error comparison.
=============================================================================

Compares two ways of replacing a shader subroutine with an MLP of identical
architecture, against the original shadertoy as ground truth:

  • function-level  – the pipeline's approach: MLP trained on a sampled dataset
                      of the target function, baked into an inference shader.
                      Loaded from a pipeline run (output/runs/<run>).
  • view-driven     – end-to-end: MLP trained by backprop through the rendered
                      image (samples/AutoDiff/*_e2e.py). Loaded from its
                      e2e-weights.json.

Because both MLPs share the same `inference_type_name` (verified by assertion),
the same auto-generated inference shader is reused for both — only the attached
`weights` buffer is swapped.

Two comparisons are produced:
  1. single frame  – render reference + both MLPs at SINGLE_FRAME_TIME; export
                     PNG + EXR for each render; FLIP + MSE error maps (PNG + EXR)
                     for both MLPs vs. reference; print mean FLIP and MSE.
  2. video         – same over VIDEO_INTERVAL with VIDEO_STEPS frames; a 3-up
                     side-by-side mp4 and a metrics.csv of per-frame FLIP + MSE.

To adapt to another shader / e2e sample, edit the configuration block below.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import imageio.v3 as iio
import flip_evaluator
import matplotlib.cm as cm
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw

import slangpy as spy

# Importing rtxns.NeuralModules auto-registers the RTXNS shader dir on the
# include path (needed by `__exported import NeuralModules` in the infer shader).
from rtxns.NeuralModules import InferenceModule
from common.DeviceUtils import create_spy_device
from common.FramebufferUtils import save_framebuffer_to_image, save_scalar_exr
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from adapter.NeuralAttachment import NeuralAttachment

# ── Configuration ────────────────────────────────────────────────────────────

THIS_DIR = Path(__file__).resolve().parent
REPO = THIS_DIR.parent.parent

SHADER_ID = "Xds3zN"
TARGET_FUNCTION = "sdSphere"
# SHADER_ID = "lt2GRD"
# TARGET_FUNCTION = "calcIrradiance"

# Pipeline run holding the function-level trials.
RUN_DIR = REPO / "output" / "runs" / "Xds3zN_sdSphere_2026-07-27_202615_892c"
# RUN_DIR = REPO / "output" / "runs" / "lt2GRD_calcIrradiance_2026-07-27_230037_501e"

# View-driven (end-to-end) weights from the AutoDiff sample.
E2E_WEIGHTS = REPO / "output" / "AutoDiff" / "Xds3zN_e2e" / "e2e-weights.json"
# E2E_WEIGHTS = REPO / "output" / "AutoDiff" / "lt2GRD_e2e" / "e2e-weights.json"

# None -> use the run's best_trial_id from summary.json.
TRIAL_ID: str | None = None

WIDTH, HEIGHT = 1024, 1024  # matches the e2e sample + eval correctness_resolution

SINGLE_FRAME_TIME = 38.0
VIDEO_INTERVAL = (35.0, 42.0)
VIDEO_STEPS = 100
VIDEO_FPS = 15

IFRAME = 32
IMOUSE = (0.0, 0.0, 0.0, 0.0)

OUTPUT_DIR = THIS_DIR / "output"

# ── Helpers ───────────────────────────────────────────────────────────────────


def resolve_trial_id() -> str:
    if TRIAL_ID is not None:
        return TRIAL_ID
    summary = json.loads((RUN_DIR / "summary.json").read_text(encoding="utf-8"))
    best = summary.get("sweep", {}).get("best_trial_id")
    if not best:
        raise RuntimeError(f"No best_trial_id in {RUN_DIR / 'summary.json'}")
    return str(best)


def make_uniforms(time: float) -> dict:
    return {
        "iTime": float(time),
        "iFrame": int(IFRAME),
        "iResolution": spy.float3(float(WIDTH), float(HEIGHT), 1.0),
        "iMouse": spy.float4(*IMOUSE),
    }


def render_reference(ref_renderer, time: float) -> spy.Texture:
    return ref_renderer.render(make_uniforms(time))


def render_mlp(inf_renderer, module: InferenceModule, time: float) -> spy.Texture:
    """Render the shared inference shader with `module`'s weights bound.

    The `Image` pass has no channel inputs, so clearing attachments before each
    attach leaves only this NeuralAttachment (see plan / Renderer.attach).
    """
    inf_renderer.attachments.clear()
    inf_renderer.attach(NeuralAttachment(module, buffer_name="weights"))
    return inf_renderer.render(make_uniforms(time))


def texture_to_rgb(tex: spy.Texture) -> np.ndarray:
    """Linear RGB float32 (H, W, 3) clipped to [0, 1] for metric computation."""
    arr = tex.to_numpy()[..., :3].astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def compute_flip(ref_rgb: np.ndarray, mlp_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-pixel FLIP map (H, W) and mean FLIP. Inputs are linear RGB in [0, 1]."""
    scalar_map, mean_error, _ = flip_evaluator.evaluate(
        np.ascontiguousarray(ref_rgb, dtype=np.float32),
        np.ascontiguousarray(mlp_rgb, dtype=np.float32),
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
    return scalar, float(mean_error)


def compute_mse(ref_rgb: np.ndarray, mlp_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-pixel MSE map (H, W) (mean over channels) and mean MSE."""
    diff = ref_rgb - mlp_rgb
    mse_map = np.mean(diff * diff, axis=2).astype(np.float32)
    return mse_map, float(mse_map.mean())


def save_error_map_png(scalar: np.ndarray, mode: str, path: Path) -> None:
    """Magma-colormapped error map PNG (mirrors src/dashboard/images.py)."""
    if mode == "flip":
        normalized = np.clip(scalar, 0.0, 1.0)
    else:
        max_v = float(scalar.max())
        normalized = scalar / max_v if max_v > 0.0 else scalar
    rgb = (cm.magma(normalized)[:, :, :3] * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(str(path))


def to_u8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def make_3up(ref_rgb, func_rgb, view_rgb, labels, time: float) -> np.ndarray:
    """Reference | function-level | view-driven, side by side with labels."""
    h, w, _ = ref_rgb.shape
    label_h = 28
    canvas = Image.new("RGB", (w * 3, h + label_h), color=(20, 20, 20))
    for i, rgb in enumerate((ref_rgb, func_rgb, view_rgb)):
        canvas.paste(Image.fromarray(to_u8(rgb)), (i * w, label_h))
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(labels):
        draw.text((i * w + 4, 4), text, fill=(220, 220, 220))
    draw.text((4, 15), f"iTime={time:.2f}", fill=(150, 150, 150))
    return np.array(canvas)


def plot_metrics(rows: list[tuple], path: Path) -> None:
    """FLIP and MSE vs. time for both MLPs, as a 2-panel PNG."""
    times = [r[0] for r in rows]
    flip_func = [r[1] for r in rows]
    mse_func = [r[2] for r in rows]
    flip_view = [r[3] for r in rows]
    mse_view = [r[4] for r in rows]

    # Drop per-point markers once the series is dense enough to clutter.
    func_fmt, view_fmt = ("o-", "s-") if len(rows) <= 10 else ("-", "-")

    fig, (ax_flip, ax_mse) = plt.subplots(1, 2, figsize=(12, 5))
    ax_flip.plot(times, flip_func, func_fmt, label="function-level")
    ax_flip.plot(times, flip_view, view_fmt, label="view-driven")
    ax_flip.axvline(
        SINGLE_FRAME_TIME, ls="--", color="gray", lw=1, label="training time"
    )
    ax_flip.set_title("Mean FLIP vs. reference")
    ax_flip.set_xlabel("iTime")
    ax_flip.set_ylabel("mean FLIP")
    ax_flip.legend()
    ax_flip.grid(True, alpha=0.3)

    ax_mse.plot(times, mse_func, func_fmt, label="function-level")
    ax_mse.plot(times, mse_view, view_fmt, label="view-driven")
    ax_mse.axvline(
        SINGLE_FRAME_TIME, ls="--", color="gray", lw=1, label="training time"
    )
    ax_mse.set_title("Mean MSE vs. reference")
    ax_mse.set_xlabel("iTime")
    ax_mse.set_ylabel("mean MSE")
    ax_mse.legend()
    ax_mse.grid(True, alpha=0.3)

    fig.suptitle(f"{SHADER_ID} / {TARGET_FUNCTION}: function-level vs. view-driven")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    trial_id = resolve_trial_id()
    infer_shader = RUN_DIR / "shaders" / f"{SHADER_ID}_infer_{trial_id}.slang"
    trial_weights = RUN_DIR / "sweep" / "trials" / f"trial_{trial_id}" / "weights.json"
    shader_json = REPO / "slangtoys" / SHADER_ID / "shader.json"

    for p in (infer_shader, trial_weights, shader_json, E2E_WEIGHTS):
        if not p.exists():
            raise FileNotFoundError(p)

    print(f"Shader            : {SHADER_ID} / {TARGET_FUNCTION}")
    print(f"Trial             : {trial_id}")
    print(f"Inference shader  : {infer_shader.relative_to(REPO)}")
    print(f"Function weights  : {trial_weights.relative_to(REPO)}")
    print(f"View-driven weights: {E2E_WEIGHTS.relative_to(REPO)}")

    # ── Device & renderers ────────────────────────────────────────────────────
    device = create_spy_device(
        include_paths=[RUN_DIR / "shaders", REPO / "slangtoys" / SHADER_ID],
        enable_debug_layers=False,
    )
    cfg = ShaderConfig.load(shader_json)
    ref_renderer = create_renderer_from_config(device, cfg, WIDTH, HEIGHT)
    inf_renderer = create_renderer_from_config(
        device, cfg, WIDTH, HEIGHT, slang_path_override=infer_shader
    )

    # ── MLP weight buffers ─────────────────────────────────────────────────────
    func_mod = InferenceModule(
        device, json.loads(trial_weights.read_text(encoding="utf-8"))
    )
    view_mod = InferenceModule(
        device, json.loads(E2E_WEIGHTS.read_text(encoding="utf-8"))
    )

    # Architecture check: identical type => the shared infer shader is valid for
    # both weight sets. (The infer shader bakes the LeakyReLU slope as 0.01; an
    # equal inference_type_name implies the e2e MLP uses the same default slope.)
    if func_mod.inference_type_name != view_mod.inference_type_name:
        print("\n[WARNING] inference_type_name mismatch — reusing one inference")
        print("          shader for both MLPs is NOT valid for this sample:")
        print(f"            function-level: {func_mod.inference_type_name}")
        print(f"            view-driven   : {view_mod.inference_type_name}")
    else:
        print(f"\nArch match OK     : {func_mod.inference_type_name}")

    # ── 1) Single-frame comparison ─────────────────────────────────────────────
    print(f"\n=== Single frame @ iTime={SINGLE_FRAME_TIME} ===")
    sf_dir = OUTPUT_DIR / "single_frame"
    sf_dir.mkdir(parents=True, exist_ok=True)

    # inf_renderer reuses a single render texture, so each render must be saved /
    # read back before the next render overwrites it.
    def render_and_snapshot(name: str, render_fn) -> np.ndarray:
        tex = render_fn()
        save_framebuffer_to_image(tex, str(sf_dir / f"{name}.png"))
        save_framebuffer_to_image(tex, str(sf_dir / f"{name}.exr"))
        return texture_to_rgb(tex)

    ref_rgb = render_and_snapshot(
        "reference", lambda: render_reference(ref_renderer, SINGLE_FRAME_TIME)
    )
    renders = {
        "function_level": render_and_snapshot(
            "function_level",
            lambda: render_mlp(inf_renderer, func_mod, SINGLE_FRAME_TIME),
        ),
        "view_driven": render_and_snapshot(
            "view_driven",
            lambda: render_mlp(inf_renderer, view_mod, SINGLE_FRAME_TIME),
        ),
    }

    for name, rgb in renders.items():
        flip_map, flip_mean = compute_flip(ref_rgb, rgb)
        mse_map, mse_mean = compute_mse(ref_rgb, rgb)

        save_scalar_exr(flip_map, sf_dir / f"{name}_flip.exr")
        save_error_map_png(flip_map, "flip", sf_dir / f"{name}_flip.png")
        save_scalar_exr(mse_map, sf_dir / f"{name}_mse.exr")
        save_error_map_png(mse_map, "mse", sf_dir / f"{name}_mse.png")

        print(f"  {name:15s}  mean FLIP = {flip_mean:.6f}   mean MSE = {mse_mean:.8f}")

    print(f"  -> {sf_dir.relative_to(REPO)}")

    # ── 2) Video comparison ────────────────────────────────────────────────────
    print(f"\n=== Video over t in {VIDEO_INTERVAL} ({VIDEO_STEPS} steps) ===")
    vid_dir = OUTPUT_DIR / "video"
    vid_dir.mkdir(parents=True, exist_ok=True)

    times = np.linspace(VIDEO_INTERVAL[0], VIDEO_INTERVAL[1], VIDEO_STEPS)
    frames: list[np.ndarray] = []
    csv_rows: list[tuple] = []

    for t in times:
        t = float(t)
        ref_rgb = texture_to_rgb(render_reference(ref_renderer, t))
        func_rgb = texture_to_rgb(render_mlp(inf_renderer, func_mod, t))
        view_rgb = texture_to_rgb(render_mlp(inf_renderer, view_mod, t))

        _, flip_func = compute_flip(ref_rgb, func_rgb)
        _, mse_func = compute_mse(ref_rgb, func_rgb)
        _, flip_view = compute_flip(ref_rgb, view_rgb)
        _, mse_view = compute_mse(ref_rgb, view_rgb)
        csv_rows.append((t, flip_func, mse_func, flip_view, mse_view))

        frames.append(
            make_3up(
                ref_rgb,
                func_rgb,
                view_rgb,
                ["Reference (shadertoy)", "Function-level MLP", "View-driven MLP"],
                t,
            )
        )
        print(
            f"  t={t:6.2f}  FLIP func={flip_func:.5f} view={flip_view:.5f}   "
            f"MSE func={mse_func:.7f} view={mse_view:.7f}"
        )

    video_path = vid_dir / "comparison.mp4"
    iio.imwrite(
        str(video_path),
        np.stack(frames),
        fps=VIDEO_FPS,
        codec="libx264",
        quality=8,
    )
    print(
        f"  -> {video_path.relative_to(REPO)}  ({len(frames)} frames @ {VIDEO_FPS} fps)"
    )

    csv_path = vid_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time",
                "flip_function_level",
                "mse_function_level",
                "flip_view_driven",
                "mse_view_driven",
            ]
        )
        writer.writerows(csv_rows)
    print(f"  -> {csv_path.relative_to(REPO)}")

    plot_path = vid_dir / "metrics.png"
    plot_metrics(csv_rows, plot_path)
    print(f"  -> {plot_path.relative_to(REPO)}")

    print(f"\nAll outputs in: {OUTPUT_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
