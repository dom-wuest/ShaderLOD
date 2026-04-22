"""Generate summary figures for a completed training run.

Usage
-----
    uv run samples/TrainingLoop/plot_run.py output/<run_id>

Outputs (written into the run directory)
-----------------------------------------
fig_renders.png   – reference | inference | per-pixel MSE heat-map
fig_dataset.png   – distance distribution | spatial x–z projection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

_SWIZZLE = ["x", "y", "z", "w"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _expand_param(name: str, float_count: int, col_start: int) -> list[tuple[int, str]]:
    if float_count == 1:
        return [(col_start, name)]
    return [(col_start + k, f"{name}.{_SWIZZLE[k]}") for k in range(float_count)]


def _load_meta(run_dir: Path):
    """Return (meta_dict, input_cols, output_cols) or None if no meta file."""
    meta_path = run_dir / "dataset_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    input_cols: list[tuple[int, str]] = []
    output_cols: list[tuple[int, str, dict]] = []
    for p in meta["inputs"]:
        input_cols.extend(_expand_param(p["name"], p["float_count"], p["column_start"]))
    for p in meta["outputs"]:
        label = "return_value" if p["is_return_value"] else p["name"]
        output_cols.extend(
            (col, lbl, p)
            for col, lbl in _expand_param(label, p["float_count"], p["column_start"])
        )
    return meta, input_cols, output_cols


# ---------------------------------------------------------------------------
# Figure 1 – renders
# ---------------------------------------------------------------------------


def _plot_renders(run_dir: Path, out_path: Path) -> None:
    ref = mpimg.imread(run_dir / "reference.png")  # float32 [0,1] for PNG
    inf = mpimg.imread(run_dir / "inference.png")

    # Clamp to [0,1] and drop alpha if present
    ref = np.clip(ref[..., :3], 0.0, 1.0)
    inf = np.clip(inf[..., :3], 0.0, 1.0)

    mse_map = np.mean((ref - inf) ** 2, axis=2)
    mean_mse = float(np.mean(mse_map))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(ref)
    axes[0].set_title("Reference")
    axes[0].axis("off")

    axes[1].imshow(inf)
    axes[1].set_title("Inference")
    axes[1].axis("off")

    vmax_mse = float(np.percentile(mse_map, 99))
    im = axes[2].imshow(mse_map, cmap="hot", vmin=0, vmax=vmax_mse)
    axes[2].set_title(f"MSE  (μ = {mean_mse:.5f},  scale 0–{vmax_mse:.5f})")
    axes[2].axis("off")
    divider = make_axes_locatable(axes[2])
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(im, cax=cax, extend="max")

    result = _load_meta(run_dir)
    title = (
        f"{result[0]['shader_id']}  ·  {result[0]['signature']}"
        if result
        else run_dir.name
    )
    plt.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2 – dataset overview
# ---------------------------------------------------------------------------


def _plot_dataset(
    run_dir: Path,
    out_path: Path,
    *,
    max_scatter: int,
    surface_threshold: float,
) -> None:
    npz = np.load(run_dir / "dataset.npz")
    train = npz["train"].astype(np.float32)

    result = _load_meta(run_dir)
    if result:
        meta, input_cols, output_cols = result
        function_name = meta["function_name"]
        scalar_outs = [
            (col, lbl) for col, lbl, p in output_cols if p.get("float_count", 1) == 1
        ]
        sdf_col, sdf_name = scalar_outs[0]
    else:
        n_in = train.shape[1] - 1
        input_cols = list(enumerate(["x", "y", "z", "radius", "e1", "e2"][:n_in]))
        sdf_col, sdf_name = train.shape[1] - 1, "distance"
        function_name = run_dir.name

    dist = train[:, sdf_col]

    rng = np.random.default_rng(0)
    idx = rng.choice(len(train), size=min(max_scatter, len(train)), replace=False)
    sdf_s = dist[idx]

    vmin, vmax = np.percentile(sdf_s, 2), np.percentile(sdf_s, 98)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.coolwarm
    thr = (vmax - vmin) * surface_threshold
    on_surface = np.abs(sdf_s) < thr

    in_indices = [col for col, _ in input_cols]
    in_labels = [lbl for _, lbl in input_cols]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Distance distribution ──────────────────────────────────────────────
    axes[0].hist(dist, bins=200, color="steelblue", edgecolor="none")
    axes[0].axvline(0, color="red", linewidth=1, linestyle="--", label="surface (d=0)")
    axes[0].set_xlabel(sdf_name)
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"{sdf_name}  ({len(dist):,} train samples)")
    axes[0].legend()

    # ── x–z projection ────────────────────────────────────────────────────
    # Use input scalar columns 0 and 2 (position.x and position.z)
    if len(in_indices) >= 3:
        cx, lx = in_indices[0], in_labels[0]
        cz, lz = in_indices[2], in_labels[2]
    elif len(in_indices) >= 2:
        cx, lx = in_indices[0], in_labels[0]
        cz, lz = in_indices[1], in_labels[1]
    else:
        cx, lx = in_indices[0], in_labels[0]
        cz, lz = sdf_col, sdf_name

    xd = train[idx, cx]
    zd = train[idx, cz]

    sc = axes[1].scatter(
        xd[~on_surface],
        zd[~on_surface],
        c=sdf_s[~on_surface],
        cmap=cmap,
        norm=norm,
        s=2,
        alpha=0.4,
        rasterized=True,
    )
    axes[1].scatter(
        xd[on_surface],
        zd[on_surface],
        c="lime",
        s=6,
        alpha=0.8,
        label=f"|{sdf_name}| < {thr:.3f}",
        rasterized=True,
    )
    axes[1].set_xlabel(lx)
    axes[1].set_ylabel(lz)
    axes[1].set_title(f"{lx} – {lz} projection")
    axes[1].set_aspect("equal", "datalim")
    axes[1].legend(markerscale=3, fontsize=8)
    fig.colorbar(sc, ax=axes[1], label=sdf_name)

    plt.suptitle(function_name)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "run_dir",
        type=Path,
        help="Path to the run output directory (contains dataset.npz etc.)",
    )
    p.add_argument(
        "--max-scatter",
        type=int,
        default=20_000,
        help="Max points shown in scatter plots (default: 20 000)",
    )
    p.add_argument(
        "--surface-threshold",
        type=float,
        default=0.05,
        help="Near-surface highlight threshold as fraction of distance range (default: 0.05)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Not a directory: {run_dir}")
    print(f"Run: {run_dir}")

    _plot_renders(run_dir, run_dir / "fig_renders.png")
    _plot_dataset(
        run_dir,
        run_dir / "fig_dataset.png",
        max_scatter=args.max_scatter,
        surface_threshold=args.surface_threshold,
    )


if __name__ == "__main__":
    main()
