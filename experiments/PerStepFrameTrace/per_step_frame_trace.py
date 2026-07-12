"""Per-step per-frame timing trace along an evaluation trajectory.

FrameTimeTrace showed that a single continuous render at a fixed ``iTime`` is elevated for
the first ~50 frames (GPU clock ramp), then settles to a noisy steady state — justifying a
one-time startup ramp plus averaging over measurement frames. But real evaluation renders
**many steps along a trajectory** (each a different ``iTime``), and the pipeline exposes two
warmup knobs: ``startup_frames`` (discarded once, before the first step) and
``warmup_per_step`` (discarded before *every* step).

This experiment answers whether ``warmup_per_step`` is needed. Given only a ``shader_id`` it
builds a ``LinearTimeGenerator`` trajectory, renders ``startup_frames`` discarded frames once
(default 100), then for every step records **all** ``measurement_frames`` individual per-frame
GPU render times (default 200) with **no per-step warmup discarded** — so the per-step
transient, if any, is visible instead of thrown away.

Hypotheses it is meant to test:

  1. After the one-time startup ramp, the first frame(s) of each subsequent step are NOT
     elevated (one startup ramp is enough → ``warmup_per_step = 0`` is safe) — or they are
     (→ ``warmup_per_step > 0`` is needed, and the plots show how many frames).
  2. The per-step mean stabilizes well before 200 measurement frames (→ the measurement
     budget can be reduced).

Because ``iTime`` changes per step, each step has a genuinely different render cost. To
separate the within-step warmup transient from that workload variation, the plots detrend
each step by its own steady-state baseline (median / mean of the frames after
``--steady-cutoff``).

Raw per-frame durations come from ``training_loop.evaluation._measure_renderer_step`` — the
one helper that returns the individual per-frame ``duration_ms`` list.

Usage:
    uv run experiments/PerStepFrameTrace/per_step_frame_trace.py SHADER_ID [options]

Examples:
    # Fast validation (small everything, tiny cooldown):
    uv run experiments/PerStepFrameTrace/per_step_frame_trace.py 7fBSWy \
        --steps 5 --measurement-frames 20 --startup-frames 10 --cooldown 2

    # Real trace:
    uv run experiments/PerStepFrameTrace/per_step_frame_trace.py 7fBSWy \
        --steps 100 --measurement-frames 200 --startup-frames 100 --cooldown 120
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from pipeline.config import TrajectoryConfig
from pipeline.runtime import build_device
from pipeline.shader_check import validate_shader_assets
from pipeline.trajectory import build_trajectory
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import _measure_renderer_step

matplotlib.use("Agg")
_THIS_DIR = Path(__file__).resolve().parent

_C_RAW = "#5b83b0"
_C_SMOOTH = "#e45756"
_C_MEAN = "#4c78a8"
_C_STEADY = "#54a24b"
_C_WARM = "#f58518"
_C_BAND = "#4c78a8"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _rolling_median(v: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or v.size == 0:
        return v.astype(np.float64)
    half = window // 2
    n = v.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = np.median(v[max(0, i - half) : min(n, i + half + 1)])
    return out


def _fine_band(
    matrix: np.ndarray, ignore_first: int, ymin: float | None, ymax: float | None
) -> tuple[float, float]:
    """Robust y-range for the steady structure, excluding the initial transient."""
    ref = matrix[:, ignore_first:] if matrix.shape[1] > ignore_first else matrix
    lo = ymin if ymin is not None else float(np.percentile(ref, 0.5)) * 0.985
    hi = ymax if ymax is not None else float(np.percentile(ref, 99.5)) * 1.03
    return lo, hi


def _scope_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _apply_rc() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _cooldown(seconds: float) -> None:
    if seconds <= 0:
        return
    print(f"    cooling down {seconds:g}s (GPU idle) ...", flush=True)
    time.sleep(seconds)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _measure_trajectory(
    *,
    renderer,
    trajectory,
    device,
    startup_frames: int,
    measurement_frames: int,
) -> list[list[float]]:
    """Render the trajectory, keeping the raw per-frame durations of every step.

    Mirrors ``training_loop.evaluation.measure_renderer_performance`` but with
    ``warmup_per_step = 0`` and without collapsing each step's frame list to
    mean/min/max/std — so the per-step transient is preserved for analysis.
    """
    if len(trajectory) == 0:
        raise ValueError("trajectory must contain at least one step")

    # One-time startup ramp on the first step's uniforms (GPU clock ramp-up).
    first_uniforms = trajectory.uniforms[0]
    for _ in range(startup_frames):
        renderer.render(first_uniforms)
        device.wait()

    steps: list[list[float]] = []
    n = len(trajectory)
    for i, uniforms in enumerate(trajectory.uniforms):
        times = _measure_renderer_step(
            renderer=renderer,
            uniforms=uniforms,
            device=device,
            measurement_frames=measurement_frames,
        )
        steps.append(times)
        if (i + 1) % max(1, n // 10) == 0 or i + 1 == n:
            arr = np.asarray(times, dtype=np.float64)
            print(
                f"    step {i + 1:>4}/{n}  mean={arr.mean():.4f}  "
                f"first={arr[0]:.4f}  min={arr.min():.4f} ms",
                flush=True,
            )
    return steps


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def _write_frametimes(path: Path, raw: np.ndarray, itimes: np.ndarray) -> None:
    """Raw samples: one row per (repeat, step, frame). ``raw`` is (repeats, steps, frames)."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["repeat", "step_index", "iTime", "frame_index", "frametime_ms"])
        n_rep, n_steps, n_frames = raw.shape
        for r in range(n_rep):
            for s in range(n_steps):
                for f in range(n_frames):
                    w.writerow([r, s, f"{itimes[s]:.6f}", f, f"{raw[r, s, f]:.6f}"])


def _write_per_step_summary(
    path: Path,
    matrix: np.ndarray,
    itimes: np.ndarray,
    *,
    steady_cutoff: int,
    warmup_probe: int,
) -> None:
    """Per step: overall stats + steady baseline + first-over-steady ratio."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "step_index",
                "iTime",
                "mean_ms",
                "std_ms",
                "min_ms",
                "max_ms",
                "steady_mean_ms",
                "first_over_steady",
            ]
        )
        for s in range(matrix.shape[0]):
            row = matrix[s]
            steady = row[steady_cutoff:] if row.size > steady_cutoff else row
            steady_mean = float(np.mean(steady))
            first = (
                float(np.mean(row[:warmup_probe])) if warmup_probe > 0 else float("nan")
            )
            ratio = (first / steady_mean) if steady_mean else float("nan")
            w.writerow(
                [
                    s,
                    f"{itimes[s]:.6f}",
                    f"{float(np.mean(row)):.6f}",
                    f"{float(np.std(row)):.6f}",
                    f"{float(np.min(row)):.6f}",
                    f"{float(np.max(row)):.6f}",
                    f"{steady_mean:.6f}",
                    f"{ratio:.6f}",
                ]
            )


def _write_within_step_index(path: Path, detrended: np.ndarray) -> None:
    """Per within-step frame index: stats of the detrended value across all steps."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_index", "mean_ms", "std_ms", "min_ms", "max_ms"])
        for f in range(detrended.shape[1]):
            st = _scope_stats(detrended[:, f])
            w.writerow(
                [
                    f,
                    f"{st['mean']:.6f}",
                    f"{st['std']:.6f}",
                    f"{st['min']:.6f}",
                    f"{st['max']:.6f}",
                ]
            )


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _plot_concatenated(
    path: Path, matrix: np.ndarray, *, smooth_window: int, shader_id: str
) -> None:
    """P1: all frames end-to-end, step boundaries marked — the sawtooth re-warm detector."""
    steps, frames = matrix.shape
    flat = matrix.reshape(-1)
    xs = np.arange(flat.size)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(xs, flat, "-", lw=0.5, alpha=0.7, color=_C_RAW, zorder=1, label="per-frame")
    smooth = _rolling_median(flat, smooth_window)
    ax.plot(xs, smooth, "-", lw=1.4, color=_C_SMOOTH, zorder=3, label="rolling median")

    # Faint boundary between steps (skip 0). Thin out if there are very many steps.
    stride = max(1, steps // 200)
    for s in range(stride, steps, stride):
        ax.axvline(s * frames, color="0.6", lw=0.4, alpha=0.35, zorder=0)

    lo, hi = _fine_band(flat.reshape(1, -1), 0, None, None)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, flat.size)
    ax.set_xlabel(f"global frame index (concatenated, {frames} frames/step)")
    ax.set_ylabel("render time (ms)")
    ax.set_title(f"Per-step frametime, concatenated — {shader_id}")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_detrended_heatmap(
    path: Path, detrended: np.ndarray, *, shader_id: str
) -> None:
    """P2: step x within-step-frame heatmap of (frametime - step steady median)."""
    steps, frames = detrended.shape
    vmax = float(np.percentile(np.abs(detrended), 99)) or 1.0

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(
        detrended,
        aspect="auto",
        origin="upper",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
        extent=(0, frames, steps, 0),
    )
    ax.grid(False)
    ax.set_xlabel("within-step frame index")
    ax.set_ylabel("trajectory step")
    ax.set_title(f"Detrended per-step frametime — {shader_id}")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("frametime − step steady median (ms)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_avg_transient(
    path: Path, detrended: np.ndarray, *, warmup_probe: int, shader_id: str
) -> None:
    """P3: cross-step average of the detrended per-frame curve, with 10-90 band."""
    frames = detrended.shape[1]
    xs = np.arange(frames)
    mean = detrended.mean(axis=0)
    p10 = np.percentile(detrended, 10, axis=0)
    p90 = np.percentile(detrended, 90, axis=0)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(
        xs, p10, p90, color=_C_BAND, alpha=0.20, lw=0, label="10-90 pct (steps)"
    )
    ax.plot(xs, mean, "-", lw=1.8, color=_C_MEAN, label="mean over steps")
    ax.axhline(0.0, color=_C_STEADY, lw=1.0, ls="--", label="steady baseline")
    if warmup_probe > 0:
        ax.axvspan(
            0,
            warmup_probe,
            color=_C_WARM,
            alpha=0.10,
            label=f"probe [0,{warmup_probe})",
        )

    # Zoom the y-axis to the transient structure (the mean curve, padded).
    span = float(np.max(np.abs(mean))) or 1.0
    ax.set_ylim(
        min(-0.2 * span, float(p10.min())), max(1.2 * span, float(mean.max()) * 1.2)
    )
    ax.set_xlim(0, frames)
    ax.set_xlabel("within-step frame index")
    ax.set_ylabel("frametime − step steady median (ms)")
    ax.set_title(f"Average per-step warmup transient — {shader_id}")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(
    path: Path, matrix: np.ndarray, *, steady_cutoff: int, tol: float, shader_id: str
) -> None:
    """P4: running mean vs #measurement frames included (normalized to steady), +-tol band."""
    steps, frames = matrix.shape
    steady_mean = matrix[:, steady_cutoff:].mean(axis=1, keepdims=True)
    steady_mean[steady_mean == 0] = 1.0
    ratio = matrix / steady_mean  # ~1.0 in steady state, comparable across steps
    avg_ratio = ratio.mean(axis=0)

    ks = np.arange(1, frames + 1)
    cummean = np.cumsum(avg_ratio) / ks
    target = float(avg_ratio[steady_cutoff:].mean())

    # Smallest k such that the running mean stays within +-tol of target thereafter.
    within = np.abs(cummean - target) <= tol * abs(target)
    k_conv = frames
    for k in range(frames):
        if within[k:].all():
            k_conv = k + 1
            break

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhspan(
        target * (1 - tol),
        target * (1 + tol),
        color=_C_STEADY,
        alpha=0.15,
        label=f"±{tol * 100:g}% band",
    )
    ax.axhline(target, color=_C_STEADY, lw=1.0, ls="--")
    ax.plot(ks, cummean, "-", lw=1.8, color=_C_MEAN, label="running mean (norm.)")
    ax.axvline(k_conv, color=_C_SMOOTH, lw=1.2, label=f"converged @ {k_conv} frames")
    ax.set_xlim(1, frames)
    ax.set_xlabel("measurement frames included (from frame 0)")
    ax.set_ylabel("running mean / steady mean")
    ax.set_title(f"Per-step mean convergence — {shader_id}")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    convergence: running mean within ±{tol * 100:g}% after {k_conv} frames")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("shader_id", help="subdirectory of slangtoys/")
    p.add_argument(
        "--steps", type=int, default=100, help="trajectory steps (num_samples)"
    )
    p.add_argument("--t-min", type=float, default=0.0, help="trajectory iTime start")
    p.add_argument("--t-max", type=float, default=10.0, help="trajectory iTime end")
    p.add_argument("-m", "--measurement-frames", type=int, default=200)
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="run the whole trajectory N times (cooldown before each) and average per cell",
    )
    p.add_argument("--startup-frames", type=int, default=100)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--iframe", type=int, default=32)
    p.add_argument(
        "--cooldown",
        type=float,
        default=120.0,
        help="GPU idle sleep before the run (s)",
    )
    p.add_argument(
        "--no-prewarm",
        action="store_true",
        help="include one-time compile/upload in frame 0",
    )
    p.add_argument(
        "--steady-cutoff",
        type=int,
        default=50,
        help="frames dropped when computing each step's steady baseline",
    )
    p.add_argument(
        "--warmup-probe",
        type=int,
        default=5,
        help="#first frames for first-over-steady ratio",
    )
    p.add_argument(
        "--smooth-window", type=int, default=15, help="rolling-median window for P1"
    )
    p.add_argument(
        "--tol",
        type=float,
        default=0.01,
        help="convergence tolerance for P4 (fraction)",
    )
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    n_frames = int(args.measurement_frames)
    repeats = max(1, int(args.repeats))
    steady_cutoff = max(0, min(int(args.steady_cutoff), n_frames - 1))
    warmup_probe = max(0, min(int(args.warmup_probe), n_frames))

    config, shader_dir = validate_shader_assets(args.shader_id)

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = args.output or (_THIS_DIR / "output" / f"{args.shader_id}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    resolution = (float(args.width), float(args.height), 1.0)
    traj_cfg = TrajectoryConfig(
        type="linear_time",
        num_samples=int(args.steps),
        time_interval=(float(args.t_min), float(args.t_max)),
        iFrame=int(args.iframe),
    )
    trajectory = build_trajectory(traj_cfg, resolution)
    itimes = np.asarray([u["iTime"] for u in trajectory.uniforms], dtype=np.float64)

    print(f"Per-step per-frame timing trace — {args.shader_id}")
    print(
        f"  trajectory: {len(trajectory)} steps, iTime {args.t_min:g}..{args.t_max:g}, iFrame={args.iframe}"
    )
    print(f"  resolution: {args.width}x{args.height}")
    print(
        f"  frames    : startup={args.startup_frames} (once)  measurement={n_frames}/step  warmup_per_step=0"
    )
    print(f"  repeats   : {repeats} (averaged per cell)")
    print(f"  baseline  : steady-cutoff={steady_cutoff}  warmup-probe={warmup_probe}")
    print(f"  cooldown  : {args.cooldown:g}s before each repeat")
    print(f"  output    : {out_dir}")

    device = build_device(include_paths=[shader_dir])
    renderer = create_renderer_from_config(
        device, config, width=int(args.width), height=int(args.height)
    )

    # Force shader-pipeline + resource creation up front so the one-time compile/upload cost
    # is not counted as frame-0 warmup (the following cooldown re-cools the clocks).
    if not args.no_prewarm:
        print("  pre-warming pipeline (untimed render) ...")
        renderer.render(trajectory.uniforms[0])
        device.wait()

    # Each repeat re-runs the full trajectory (cooldown + startup ramp) and yields a
    # (steps x frames) matrix; averaging the repeats per cell denoises every sample.
    repeat_mats: list[np.ndarray] = []
    for r in range(repeats):
        print(f"\n[repeat {r + 1}/{repeats}]")
        _cooldown(args.cooldown)
        t0 = time.perf_counter()
        steps = _measure_trajectory(
            renderer=renderer,
            trajectory=trajectory,
            device=device,
            startup_frames=int(args.startup_frames),
            measurement_frames=n_frames,
        )
        dt = time.perf_counter() - t0
        m = min(len(s) for s in steps)
        mat = np.asarray([s[:m] for s in steps], dtype=np.float64)
        repeat_mats.append(mat)
        print(f"    captured {mat.shape[0]} steps x {mat.shape[1]} frames in {dt:.1f}s")

    # Trim to a common shape and stack -> (repeats, steps, frames); average per cell.
    min_steps = min(mm.shape[0] for mm in repeat_mats)
    min_frames = min(mm.shape[1] for mm in repeat_mats)
    raw = np.stack([mm[:min_steps, :min_frames] for mm in repeat_mats], axis=0)
    itimes = itimes[:min_steps]
    matrix = raw.mean(axis=0)
    print(
        f"\nCaptured {raw.shape[0]} repeat(s) x {matrix.shape[0]} steps "
        f"x {matrix.shape[1]} frames"
    )

    # Detrend each step by its own steady-state median (isolates the within-step transient).
    steady_median = np.median(
        matrix[:, steady_cutoff:] if matrix.shape[1] > steady_cutoff else matrix,
        axis=1,
        keepdims=True,
    )
    detrended = matrix - steady_median

    # CSVs.
    _write_frametimes(out_dir / "frametimes.csv", raw, itimes)
    _write_per_step_summary(
        out_dir / "per_step_summary.csv",
        matrix,
        itimes,
        steady_cutoff=steady_cutoff,
        warmup_probe=warmup_probe,
    )
    _write_within_step_index(out_dir / "within_step_index_summary.csv", detrended)

    # Plots.
    _apply_rc()
    _plot_concatenated(
        out_dir / "concatenated_series.png",
        matrix,
        smooth_window=int(args.smooth_window),
        shader_id=args.shader_id,
    )
    _plot_detrended_heatmap(
        out_dir / "detrended_heatmap.png", detrended, shader_id=args.shader_id
    )
    _plot_avg_transient(
        out_dir / "avg_transient_curve.png",
        detrended,
        warmup_probe=warmup_probe,
        shader_id=args.shader_id,
    )
    _plot_convergence(
        out_dir / "convergence.png",
        matrix,
        steady_cutoff=steady_cutoff,
        tol=float(args.tol),
        shader_id=args.shader_id,
    )

    print("\nDone. Wrote:")
    for name in [
        "frametimes.csv",
        "per_step_summary.csv",
        "within_step_index_summary.csv",
        "concatenated_series.png",
        "detrended_heatmap.png",
        "avg_transient_curve.png",
        "convergence.png",
    ]:
        print(f"  {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
