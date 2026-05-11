"""LUT example: create → fill (GPU compute) → sample (GPU) → compare → plot.

Test cases
----------
A  1D, res=128,       1 output  – linear ramp f(x)=x
B  2D, res=64×64,     4 outputs – Gaussian + sinusoidal channels
C  2D, res=16×64,     1 output  – additive ramp (non-uniform resolution demo)
D  3D, res=32×32×32,  3 outputs – sin/cos trigonometric
E  4D, res=16×16×16×16, 1 output – 4-D isotropic Gaussian

For each case:
  * Fill with a compute shader
  * Sample nearest + linear on GPU; compare to CPU ground truth
  * Print stats: memory, reads per lookup, max/mean absolute error
  * Plot: line chart (1D), heatmap (2D), 2-D slices (3D/4D)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import slangpy as spy

from common.DeviceUtils import create_spy_device
from lut import LUT, LUTConfig

# ── project paths ──────────────────────────────────────────────────────────────
_SAMPLE_DIR = Path(__file__).parent
_REPO_ROOT = _SAMPLE_DIR.parent.parent
_OUTPUT_DIR = _REPO_ROOT / "output" / "LUT"


# ─────────────────────────────────────────────────────────────────────────────
# CPU ground-truth functions  (match the Slang fill shaders exactly)
# ─────────────────────────────────────────────────────────────────────────────


def _gt_1d_ramp(x: np.ndarray) -> np.ndarray:
    """f(x) = x, x ∈ [0, 1]; output in [0, 1]."""
    return x.reshape(-1, 1)


def _gt_2d_gaussian(xy: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """4-channel Gaussian + sinusoidal output.  xy shape (N, 2), domain ∈ [-2, 2]²."""
    x, y = xy[:, 0], xy[:, 1]
    gauss = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    g_min, g_max = 0.0, 1.0
    return np.stack(
        [
            (gauss - g_min) / (g_max - g_min),
            np.sin(np.pi * x) * 0.5 + 0.5,
            np.cos(np.pi * y) * 0.5 + 0.5,
            np.sin(np.pi * (x + y)) * 0.5 + 0.5,
        ],
        axis=1,
    )


def _gt_2d_ramp_nonuniform(xy: np.ndarray) -> np.ndarray:
    """f(x,y) = 0.5x + 0.5y.  xy shape (N, 2)."""
    x, y = xy[:, 0], xy[:, 1]
    val = 0.5 * x + 0.5 * y
    return np.stack([val, x, y, np.zeros_like(x)], axis=1)


def _gt_3d_sincos(xyz: np.ndarray) -> np.ndarray:
    """4-channel trig output.  xyz shape (N, 3), domain ∈ [0, 1]³."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    pi = np.pi
    sx = np.sin(pi * x)
    cy = np.cos(pi * y)
    sz = np.sin(pi * z)
    return np.stack(
        [
            sx * 0.5 + 0.5,
            cy * 0.5 + 0.5,
            sz * 0.5 + 0.5,
            sx * cy * sz * 0.5 + 0.5,
        ],
        axis=1,
    )


def _gt_4d_gaussian(xyzw: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """4-D isotropic Gaussian.  xyzw shape (N, 4), domain ∈ [-1, 1]⁴."""
    r2 = np.sum(xyzw**2, axis=1) / (2 * sigma**2)
    gauss = np.exp(-r2)
    return gauss.reshape(-1, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Error + stats helpers
# ─────────────────────────────────────────────────────────────────────────────


def _errors(pred: np.ndarray, gt: np.ndarray) -> dict:
    diff = np.abs(pred - gt)
    return {
        "max_err": float(np.max(diff)),
        "mean_err": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
    }


def _print_stats(name: str, lut: LUT, errs_nn: dict, errs_lin: dict) -> None:
    s = lut.stats()
    print(f"\n{'─' * 60}")
    print(f"  {name}")
    print(f"{'─' * 60}")
    print(
        f"  input_dim={s['input_dim']}  output_dim={s['output_dim']}  "
        f"res={s['resolutions']}"
    )
    print(
        f"  textures={s['num_textures']}  "
        f"total_texels={s['total_texels']:,}  "
        f"memory={s['memory_mb']:.5f} MB ({s['memory_bytes']:,} bytes)"
    )
    print(
        f"  reads/lookup  nearest={s['reads_per_lookup_nearest']}  "
        f"linear={s['reads_per_lookup_linear']}"
    )
    print(
        f"  nearest   max={errs_nn['max_err']:.5f}  "
        f"mean={errs_nn['mean_err']:.5f}  "
        f"rmse={errs_nn['rmse']:.5f}"
    )
    print(
        f"  linear    max={errs_lin['max_err']:.5f}  "
        f"mean={errs_lin['mean_err']:.5f}  "
        f"rmse={errs_lin['rmse']:.5f}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────


def _plot_1d(
    name: str,
    x: np.ndarray,
    gt: np.ndarray,
    nn: np.ndarray,
    lin: np.ndarray,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, gt[:, 0], label="Ground truth", lw=2)
    axes[0].plot(x, nn[:, 0], label="Nearest", lw=1.5, ls="--")
    axes[0].plot(x, lin[:, 0], label="Linear", lw=1.5, ls=":")
    axes[0].set_title(f"{name} – output ch0")
    axes[0].legend()

    axes[1].plot(x, np.abs(nn[:, 0] - gt[:, 0]), label="|Nearest - GT|")
    axes[1].plot(x, np.abs(lin[:, 0] - gt[:, 0]), label="|Linear  - GT|")
    axes[1].set_title("Absolute error")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / f"{name.replace(' ', '_')}.png", dpi=120)
    plt.close(fig)


def _plot_2d_errors(
    name: str,
    gt: np.ndarray,
    nn: np.ndarray,
    lin: np.ndarray,
    res_x: int,
    res_y: int,
    out_dir: Path,
    channels: int = 1,
) -> None:
    """5 columns per channel: GT | Nearest | Linear | NN error | Lin error.
    Both error columns share the same vmax across all channels in the figure.
    """
    # Compute shared error scale across all channels.
    nn_maxes = [float(np.abs(nn[:, c] - gt[:, c]).max()) for c in range(channels)]
    lin_maxes = [float(np.abs(lin[:, c] - gt[:, c]).max()) for c in range(channels)]
    err_max = max(max(nn_maxes), max(lin_maxes), 1e-8)

    fig, axes = plt.subplots(channels, 5, figsize=(20, 4 * channels))
    if channels == 1:
        axes = axes[np.newaxis, :]

    for c in range(channels):
        gt_img = gt[:, c].reshape(res_y, res_x)
        nn_img = nn[:, c].reshape(res_y, res_x)
        lin_img = lin[:, c].reshape(res_y, res_x)
        nn_err = np.abs(nn_img - gt_img)
        lin_err = np.abs(lin_img - gt_img)

        for col, (img, title, vmin, vmax) in enumerate(
            [
                (gt_img, f"GT ch{c}", 0, 1),
                (nn_img, f"Nearest ch{c}", 0, 1),
                (lin_img, f"Linear ch{c}", 0, 1),
                (nn_err, f"NN err ch{c}", 0, err_max),
                (lin_err, f"Lin err ch{c}", 0, err_max),
            ]
        ):
            im = axes[c, col].imshow(img, origin="lower", vmin=vmin, vmax=vmax)
            axes[c, col].set_title(title)
            plt.colorbar(im, ax=axes[c, col])

    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name.replace(' ', '_')}.png", dpi=120)
    plt.close(fig)


def _plot_3d_slices(
    name: str,
    gt: np.ndarray,
    nn: np.ndarray,
    lin: np.ndarray,
    res_x: int,
    res_y: int,
    res_z: int,
    out_dir: Path,
    channels: int = 3,
) -> None:
    mid_z = res_z // 2
    # Reshape to (z, y, x, ch)
    gt4 = gt.reshape(res_z, res_y, res_x, -1)
    lin4 = lin.reshape(res_z, res_y, res_x, -1)

    fig, axes = plt.subplots(1, channels, figsize=(5 * channels, 4))
    for c in range(channels):
        err_lin = np.abs(lin4[mid_z, :, :, c] - gt4[mid_z, :, :, c])
        im = axes[c].imshow(err_lin, origin="lower")
        axes[c].set_title(f"Linear err ch{c}  (z={mid_z})")
        plt.colorbar(im, ax=axes[c])

    fig.suptitle(f"{name} – mid-slice linear error")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name.replace(' ', '_')}.png", dpi=120)
    plt.close(fig)


def _plot_4d_summary(
    name: str,
    gt: np.ndarray,
    nn: np.ndarray,
    lin: np.ndarray,
    out_dir: Path,
) -> None:
    errs_nn = np.abs(nn - gt).flatten()
    errs_lin = np.abs(lin - gt).flatten()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errs_nn, bins=50, alpha=0.6, label="Nearest")
    ax.hist(errs_lin, bins=50, alpha=0.6, label="Linear")
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("Count")
    ax.set_title(name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{name.replace(' ', '_')}.png", dpi=120)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Individual test cases
# ─────────────────────────────────────────────────────────────────────────────


def run_case_a(device: spy.Device, fill_mod, samp_mod, out_dir: Path) -> None:
    """Case A – 1D linear ramp."""
    cfg = LUTConfig(
        input_dim=1,
        output_dim=1,
        resolutions=[128],
        in_domain=[(0.0, 1.0)],
        out_domain=[(0.0, 1.0)],
    )
    lut = LUT(device, cfg)
    lut.fill_from_shader(fill_mod, "fill_1d_ramp")

    # Dense query grid
    N = 1000
    x = np.linspace(0.0, 1.0, N, dtype=np.float32)
    queries = x.reshape(-1, 1)

    gt = _gt_1d_ramp(x)
    nn = lut.sample_gpu(samp_mod, queries, nearest=True)
    lin = lut.sample_gpu(samp_mod, queries, nearest=False)

    errs_nn = _errors(nn, gt)
    errs_lin = _errors(lin, gt)
    _print_stats("Case A – 1D ramp", lut, errs_nn, errs_lin)
    _plot_1d("Case_A_1D_ramp", x, gt, nn, lin, out_dir)


def run_case_b(device: spy.Device, fill_mod, samp_mod, out_dir: Path) -> None:
    """Case B – 2D Gaussian + sinusoidal, 4 outputs."""
    sigma = 1.0
    cfg = LUTConfig(
        input_dim=2,
        output_dim=4,
        resolutions=[64, 64],
        in_domain=[(-2.0, 2.0), (-2.0, 2.0)],
        out_domain=[(0.0, 1.0)] * 4,
    )
    lut = LUT(device, cfg)
    lut.fill_from_shader(
        fill_mod,
        "fill_2d_gaussian",
        sigma=sigma,
        domain_min=[-2.0, -2.0],
        domain_max=[2.0, 2.0],
        g_min=0.0,
        g_max=1.0,
    )

    xs = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    ys = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)
    queries = np.stack([xg.ravel(), yg.ravel()], axis=1)

    gt = _gt_2d_gaussian(queries, sigma=sigma)
    nn = lut.sample_gpu(samp_mod, queries, nearest=True)[:, :4]
    lin = lut.sample_gpu(samp_mod, queries, nearest=False)[:, :4]

    errs_nn = _errors(nn, gt)
    errs_lin = _errors(lin, gt)
    _print_stats("Case B – 2D Gaussian ×4ch", lut, errs_nn, errs_lin)
    _plot_2d_errors("Case_B_2D_gaussian", gt, nn, lin, 64, 64, out_dir, channels=4)


def run_case_c(device: spy.Device, fill_mod, samp_mod, out_dir: Path) -> None:
    """Case C – 2D ramp with non-uniform resolution (16 × 64)."""
    cfg = LUTConfig(
        input_dim=2,
        output_dim=1,
        resolutions=[16, 64],  # non-uniform!
        in_domain=[(0.0, 1.0), (0.0, 1.0)],
        out_domain=[(0.0, 1.0)],
    )
    lut = LUT(device, cfg)
    lut.fill_from_shader(fill_mod, "fill_2d_ramp_nonuniform")

    xs = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)
    queries = np.stack([xg.ravel(), yg.ravel()], axis=1)

    gt_full = _gt_2d_ramp_nonuniform(queries)  # shape (N, 4)
    gt = gt_full[:, :1]
    nn = lut.sample_gpu(samp_mod, queries, nearest=True)[:, :1]
    lin = lut.sample_gpu(samp_mod, queries, nearest=False)[:, :1]

    errs_nn = _errors(nn, gt)
    errs_lin = _errors(lin, gt)
    _print_stats("Case C – 2D non-uniform res 16×64", lut, errs_nn, errs_lin)
    _plot_2d_errors("Case_C_2D_nonuniform", gt, nn, lin, 64, 64, out_dir, channels=1)


def run_case_d(device: spy.Device, fill_mod, samp_mod, out_dir: Path) -> None:
    """Case D – 3D sincos, 3 outputs."""
    res = 32
    cfg = LUTConfig(
        input_dim=3,
        output_dim=3,
        resolutions=[res, res, res],
        in_domain=[(0.0, 1.0)] * 3,
        out_domain=[(0.0, 1.0)] * 3,
    )
    lut = LUT(device, cfg)
    lut.fill_from_shader(fill_mod, "fill_3d_sincos")

    # Slice at z=0.5 for evaluation
    N2 = 64
    xs = np.linspace(0.0, 1.0, N2, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, N2, dtype=np.float32)
    zs = np.full((N2 * N2,), 0.5, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)
    queries = np.stack([xg.ravel(), yg.ravel(), zs], axis=1)

    gt = _gt_3d_sincos(queries)[:, :3]
    nn = lut.sample_gpu(samp_mod, queries, nearest=True)[:, :3]
    lin = lut.sample_gpu(samp_mod, queries, nearest=False)[:, :3]

    errs_nn = _errors(nn, gt)
    errs_lin = _errors(lin, gt)
    _print_stats("Case D – 3D sincos ×3ch", lut, errs_nn, errs_lin)
    _plot_2d_errors("Case_D_3D_sincos", gt, nn, lin, N2, N2, out_dir, channels=3)


def run_case_e(device: spy.Device, fill_mod, samp_mod, out_dir: Path) -> None:
    """Case E – 4D isotropic Gaussian."""
    sigma = 1.0
    res4 = 16
    cfg = LUTConfig(
        input_dim=4,
        output_dim=1,
        resolutions=[res4] * 4,
        in_domain=[(-1.0, 1.0)] * 4,
        out_domain=[(0.0, 1.0)],
    )
    lut = LUT(device, cfg)
    lut.fill_from_shader(
        fill_mod,
        "fill_4d_gaussian",
        res2=res4,
        res3=res4,
        sigma=sigma,
    )

    # Random query points
    rng = np.random.default_rng(42)
    N = 10_000
    queries = rng.uniform(-1.0, 1.0, size=(N, 4)).astype(np.float32)

    gt = _gt_4d_gaussian(queries, sigma=sigma)
    nn = lut.sample_gpu(samp_mod, queries, nearest=True)[:, :1]
    lin = lut.sample_gpu(samp_mod, queries, nearest=False)[:, :1]

    errs_nn = _errors(nn, gt)
    errs_lin = _errors(lin, gt)
    _print_stats("Case E – 4D Gaussian", lut, errs_nn, errs_lin)
    _plot_4d_summary("Case_E_4D_gaussian", gt, nn, lin, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(
        include_paths=[_SAMPLE_DIR],
        enable_debug_layers=False,
    )

    fill_mod = spy.Module.load_from_file(
        device, (_SAMPLE_DIR / "lut_fill.slang").as_posix()
    )
    samp_mod = spy.Module.load_from_file(
        device, (_SAMPLE_DIR / "lut_sample.slang").as_posix()
    )

    print("=" * 60)
    print("  LUT example: fill → sample → compare")
    print("=" * 60)

    run_case_a(device, fill_mod, samp_mod, _OUTPUT_DIR)
    run_case_b(device, fill_mod, samp_mod, _OUTPUT_DIR)
    run_case_c(device, fill_mod, samp_mod, _OUTPUT_DIR)
    run_case_d(device, fill_mod, samp_mod, _OUTPUT_DIR)
    run_case_e(device, fill_mod, samp_mod, _OUTPUT_DIR)

    print(f"\nPlots saved to: {_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
