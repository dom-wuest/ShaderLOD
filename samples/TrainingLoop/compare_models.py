"""
compare_models.py
─────────────────
Generates a compact comparison figure for one shader:

  Top row    reference | E2E render | TrainingLoop render
  Bottom row MSE vs iTime (small) | E2E per-pixel MAE | TL per-pixel MAE

The E2E/TL image columns are pixel-aligned with their diff maps below.

Usage
-----
  uv run python compare_models.py
  uv run python compare_models.py --shader-id lt2GRD
  uv run python compare_models.py --shader-id Xds3zN --tl-run ../../output/Xds3zN_20260422_143458
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── Project path setup ────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import slangpy as spy
from common import create_spy_device
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule
from adapter.NeuralAttachment import NeuralAttachment
from shader_cfg.ShaderConfig import ShaderConfig


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--shader-id", default="Xds3zN")
    p.add_argument(
        "--tl-run",
        default=None,
        help="TrainingLoop run dir. Auto-selects latest if omitted.",
    )
    p.add_argument(
        "--itime",
        type=float,
        default=38.0,
        help="iTime for the single-frame comparison row (default: 38.0).",
    )
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--time-start", type=float, default=0.0)
    p.add_argument("--time-stop", type=float, default=61.0)
    p.add_argument("--time-step", type=float, default=1.0)
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────


def locate_tl_run(output_root: Path, shader_id: str, tl_run_arg: str | None) -> Path:
    if tl_run_arg is not None:
        return Path(tl_run_arg).resolve()
    candidates = sorted(
        [
            d
            for d in output_root.iterdir()
            if d.is_dir()
            and d.name.startswith(f"{shader_id}_")
            and (d / "TrainingLoop-weights.json").exists()
        ],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No TrainingLoop run for '{shader_id}' in {output_root}."
        )
    return candidates[0]


def texture_to_float32(tex: spy.Texture) -> np.ndarray:
    bm = tex.to_bitmap()
    bm.convert(
        spy.Bitmap.PixelFormat.rgb, spy.Bitmap.ComponentType.float32, srgb_gamma=False
    )
    return np.array(bm, dtype=np.float32)


def render_all(
    ref_r: FragmentRenderer,
    e2e_r: FragmentRenderer,
    tl_r: FragmentRenderer,
    uniforms: dict,
):
    ref = texture_to_float32(ref_r.render(uniforms))
    e2e = texture_to_float32(e2e_r.render(uniforms))
    tl = texture_to_float32(tl_r.render(uniforms))
    ref_r.device.wait_for_idle()
    return ref, e2e, tl


def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    output_root = _PROJECT_ROOT / "output"
    slangtoys_root = _PROJECT_ROOT / "slangtoys"

    # ── Locate files ──────────────────────────────────────────────────────────
    e2e_weights_path = (
        output_root / "AutoDiff" / f"{args.shader_id}_e2e" / "e2e-weights.json"
    )
    if not e2e_weights_path.exists():
        raise FileNotFoundError(
            f"E2E weights not found: {e2e_weights_path}\n"
            f"Run samples/AutoDiff/{args.shader_id}_e2e.py first."
        )
    tl_run_dir = locate_tl_run(output_root, args.shader_id, args.tl_run)
    tl_weights_path = tl_run_dir / "TrainingLoop-weights.json"
    tl_inference_shader = tl_run_dir / f"{args.shader_id}_inference.slang"

    print(f"Shader ID         : {args.shader_id}")
    print(f"E2E weights       : {e2e_weights_path}")
    print(f"TrainingLoop run  : {tl_run_dir.name}")

    # ── Load weights & build device ───────────────────────────────────────────
    with open(e2e_weights_path) as f:
        e2e_dict = json.load(f)
    with open(tl_weights_path) as f:
        tl_dict = json.load(f)

    tmp_dir = Path(tempfile.mkdtemp(prefix="compare_models_"))
    device = create_spy_device(
        include_paths=[tmp_dir, tl_run_dir],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    e2e_model = InferenceModule(device, e2e_dict)
    tl_model = InferenceModule(device, tl_dict)

    assert e2e_model.get_initializer() == tl_model.get_initializer(), (
        "CoopVec initializer strings differ – both models must share the same "
        "MLP architecture (layers, widths, dtype)."
    )

    with open(tmp_dir / "model_initializer_autogen.h", "w") as fh:
        fh.write(f"#define MODEL_TYPE {e2e_model.inference_type_name}\n")
        fh.write(f"#define MODEL_INITIALIZER {e2e_model.get_initializer()}\n")
        fh.write(f"#define VECTOR_FORMAT {e2e_model.elem_name}\n")

    # ── Renderers ─────────────────────────────────────────────────────────────
    canonical_cfg = ShaderConfig.load(
        (slangtoys_root / args.shader_id / "shader.json").as_posix()
    )
    ref_renderer = FragmentRenderer(
        device=device,
        slang_path=canonical_cfg.get_slang_path(),
        width=args.width,
        height=args.height,
    )
    e2e_renderer = FragmentRenderer(
        device=device,
        slang_path=tl_inference_shader,
        width=args.width,
        height=args.height,
    )
    e2e_renderer.attach(NeuralAttachment(e2e_model, buffer_name="weights"))
    tl_renderer = FragmentRenderer(
        device=device,
        slang_path=tl_inference_shader,
        width=args.width,
        height=args.height,
    )
    tl_renderer.attach(NeuralAttachment(tl_model, buffer_name="weights"))

    base_uniforms = {
        "iResolution": [float(args.width), float(args.height), 1.0],
        "iTime": args.itime,
        "iFrame": 0,
        "iMouse": [0.0, 0.0, 0.0, 0.0],
    }

    # ── Single-frame render ───────────────────────────────────────────────────
    print(f"Single-frame render (iTime={args.itime}) …")
    ref_img, e2e_img, tl_img = render_all(
        ref_renderer, e2e_renderer, tl_renderer, base_uniforms
    )
    mse_e2e_single = float(np.mean((e2e_img - ref_img) ** 2))
    mse_tl_single = float(np.mean((tl_img - ref_img) ** 2))
    print(f"  MSE E2E={mse_e2e_single:.5f}  TL={mse_tl_single:.5f}")

    diff_e2e = np.mean(np.abs(e2e_img - ref_img), axis=2)
    diff_tl = np.mean(np.abs(tl_img - ref_img), axis=2)
    diff_vmax = max(diff_e2e.max(), diff_tl.max())

    # ── Temporal sweep ────────────────────────────────────────────────────────
    times = np.arange(args.time_start, args.time_stop, args.time_step)
    mse_e2e_t, mse_tl_t = [], []
    print(f"Temporal sweep: {len(times)} frames …")
    for i, t in enumerate(times):
        r, e, tl = render_all(
            ref_renderer,
            e2e_renderer,
            tl_renderer,
            {**base_uniforms, "iTime": float(t)},
        )
        mse_e2e_t.append(float(np.mean((e - r) ** 2)))
        mse_tl_t.append(float(np.mean((tl - r) ** 2)))
        if (i + 1) % 10 == 0 or i == len(times) - 1:
            print(f"  {i + 1}/{len(times)}")
    mse_e2e_t = np.array(mse_e2e_t)
    mse_tl_t = np.array(mse_tl_t)

    # ── Figure ────────────────────────────────────────────────────────────────
    #
    # Single GridSpec(2, 3) with shared column widths ensures the diff maps
    # in row 1 are exactly the same size as the renders in row 0.
    #
    #   [0,0] reference   [0,1] E2E render  [0,2] TL render
    #   [1,0] MSE/time    [1,1] E2E MAE     [1,2] TL MAE
    #
    # Col 0 is narrower (MSE plot + reference); cols 1-2 are image-sized.
    # Both rows have equal height so renders and diff maps are the same size.

    img_px = args.width  # square renders
    col_inch = img_px / 100  # ≈2.56 in at 100 dpi per image column

    fig_w = col_inch * 3 + 0.25  # cols + colorbar gap
    fig_h = col_inch * 2  # 2 equal rows, each as tall as an image

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)

    # One GridSpec for the whole figure – column widths are shared across rows
    # Add an extra narrow column (last column) for a dedicated colorbar
    gs = gridspec.GridSpec(
        2,
        4,
        figure=fig,
        width_ratios=[col_inch, col_inch, col_inch, 0.2],
        height_ratios=[1, 1],
        hspace=0.06,
        wspace=0.03,
        left=0.0,
        right=1.0,
        top=1.0,
        bottom=0.0,
    )

    ax_ref = fig.add_subplot(gs[0, 0])
    ax_e2e = fig.add_subplot(gs[0, 1])
    ax_tl = fig.add_subplot(gs[0, 2])
    ax_mse = fig.add_subplot(gs[1, 0])
    ax_de2e = fig.add_subplot(gs[1, 1])
    ax_dtl = fig.add_subplot(gs[1, 2])
    empty_ax = fig.add_subplot(gs[0, 3])  # dummy axis for colorbar alignment
    empty_ax.axis("off")  # hide dummy axis
    ax_cbar = fig.add_subplot(gs[1, 3])

    # ── Top row: renders ──────────────────────────────────────────────────────
    for ax, img, title in [
        (ax_ref, ref_img, "Reference"),
        (ax_e2e, e2e_img, f"E2E  MSE={mse_e2e_single:.2e}"),
        (ax_tl, tl_img, f"TrainingLoop  MSE={mse_tl_single:.2e}"),
    ]:
        ax.imshow(to_u8(img), interpolation="nearest")
        ax.set_title(title, fontsize=7, pad=2)
        ax.axis("off")

    # ── Bottom-left: MSE over time ────────────────────────────────────────────
    ax_mse.plot(
        times,
        mse_e2e_t,
        color="tab:orange",
        lw=1.0,
        label=f"E2E  μ={mse_e2e_t.mean():.2e}",
    )
    ax_mse.plot(
        times, mse_tl_t, color="tab:blue", lw=1.0, label=f"TL  μ={mse_tl_t.mean():.2e}"
    )
    ax_mse.axvline(args.itime, color="grey", lw=0.7, ls="--")
    ax_mse.set_xlabel("iTime", fontsize=6)
    ax_mse.set_ylabel("MSE", fontsize=6)
    ax_mse.set_title("MSE vs iTime", fontsize=7, pad=2)
    ax_mse.tick_params(labelsize=5)
    # Reduce plotting area to 80% of the GridSpec cell so the legend below
    # fits inside the cell (legend uses axes-relative bbox_to_anchor).
    pos = ax_mse.get_position()
    new_height = pos.height * 0.8
    new_pos = [pos.x0, pos.y0 + (pos.height - new_height), pos.width, new_height]
    ax_mse.set_position(new_pos)

    # Draw mean lines for both series so the temporal bias is visible
    ax_mse.axhline(mse_e2e_t.mean(), color="tab:orange", lw=0.7, ls="--")
    ax_mse.axhline(mse_tl_t.mean(), color="tab:blue", lw=0.7, ls="--")

    ax_mse.legend(
        bbox_to_anchor=(0.0, -0.25, 1.0, 0.102),
        loc="lower left",
        fontsize=5,
        framealpha=0.7,
        ncol=2,
        borderpad=0.4,
        handlelength=1.2,
    )
    ax_mse.grid(True, alpha=0.3, lw=0.4)
    for spine in ax_mse.spines.values():
        spine.set_linewidth(0.4)

    # ── Bottom-centre / right: per-pixel MAE heatmaps ────────────────────────
    for ax, diff, label in [
        (ax_de2e, diff_e2e, "E2E MAE"),
        (ax_dtl, diff_tl, "TL MAE"),
    ]:
        ax.imshow(
            diff,
            cmap="hot",
            vmin=0,
            vmax=diff_vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(label, fontsize=7, pad=2)
        ax.axis("off")

    # Shared colorbar placed in its own narrow column to avoid shrinking
    # the TL MAE axis.
    sm = plt.cm.ScalarMappable(cmap="hot", norm=plt.Normalize(vmin=0, vmax=diff_vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax_cbar, orientation="vertical")
    cbar.ax.tick_params(labelsize=5)
    cbar.set_label("mean |err|", fontsize=5)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = output_root / "AutoDiff" / f"{args.shader_id}_e2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.02)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
