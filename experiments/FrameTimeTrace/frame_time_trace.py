"""Per-frame timing trace: render one shader at a fixed iTime for N frames.

The StartupFrameSweep experiment showed (at per-*step* granularity) that a cold GPU makes
the first measured step slow and noisy, settling after ~10 frames. This experiment drops to
per-*frame* granularity: given only a ``shader_id``, it loads that shadertoy, renders it at
a single fixed ``iTime`` for N frames (default 1000), and stores **every individual per-frame
GPU render time**. No run / trial is involved — just the shader.

Hypotheses it is meant to demonstrate:

  1. The first ~10-20 frames are elevated, then frametime generally decreases (GPU clock
     ramp) — the same warmup seen in StartupFrameSweep, now frame-by-frame.
  2. A residual noise / variance remains in the steady state (it never settles to a constant).

Together these justify the pipeline design of (1) rendering several warmup frames and
(2) averaging over several measurement frames.

All uniforms are held identical across every frame (fixed iTime, iFrame, iMouse) so the
workload is constant and the only variation is GPU warmup + residual noise. A ``--cooldown``
idle sleep runs before each trace so the GPU starts cold and the ramp is visible; a single
untimed pre-warm render forces shader-pipeline / resource creation up front so the one-time
compile/upload cost is not baked into frame 0 (use ``--no-prewarm`` to include it).

Raw per-frame durations come from ``training_loop.evaluation._measure_renderer_step`` — the
one helper that returns the individual per-frame ``duration_ms`` list (the rest of the
pipeline reduces it to per-step mean/min/max/std).

Usage:
    uv run experiments/FrameTimeTrace/frame_time_trace.py SHADER_ID [options]

Examples:
    # Fast validation (small N, tiny cooldown):
    uv run experiments/FrameTimeTrace/frame_time_trace.py 7fBSWy \
        --num-frames 200 --repeats 1 --cooldown 2

    # Real trace:
    uv run experiments/FrameTimeTrace/frame_time_trace.py 7fBSWy \
        --time 0 --num-frames 1000 --cooldown 120 --repeats 3
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from pipeline.runtime import build_device
from pipeline.shader_check import validate_shader_assets
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import _measure_renderer_step

matplotlib.use("Agg")
_THIS_DIR = Path(__file__).resolve().parent

_C_RAW = "#5b83b0"
_C_SMOOTH = "#e45756"
_C_MEAN = "#4c78a8"
_C_STEADY = "#54a24b"
_C_WARM = "#f58518"
_C_OFF = "#b279a2"

# GPU-metric palette (timeline / panel plots).
_C_SM = "#e45756"  # SM clock
_C_MEM = "#4c78a8"  # memory clock
_C_GFX = "#f58518"  # graphics clock
_C_UTILG = "#54a24b"  # gpu utilisation
_C_UTILM = "#b279a2"  # memory utilisation
_C_TEMP = "#e45756"  # temperature
_C_POWER = "#f58518"  # power
_C_DT = "#4c78a8"  # sample spacing diagnostic
_C_THR = "#b279a2"  # throttle bits
_C_REGION = "#54a24b"  # render-window shading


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


def _stack(traces: list[np.ndarray]) -> np.ndarray:
    m = min(t.size for t in traces)
    return np.asarray([t[:m] for t in traces], dtype=np.float64)


def _fine_band(
    matrix: np.ndarray, ignore_first: int, ymin: float | None, ymax: float | None
) -> tuple[float, float]:
    """Robust y-range for the steady structure, excluding the initial transient.

    The extreme transient is always at the very start, so we compute the band from
    frames >= ``ignore_first`` (across all repeats), then pad a little.
    """
    ref = matrix[:, ignore_first:] if matrix.shape[1] > ignore_first else matrix
    lo = ymin if ymin is not None else float(np.percentile(ref, 0.5)) * 0.985
    hi = ymax if ymax is not None else float(np.percentile(ref, 99.5)) * 1.03
    return lo, hi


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


def _plot_raw_layers(ax, traces, smooth, cutoff, *, label_raw=True):
    """Shared: raw data + bold rolling-median smoother + warmup shading.

    Raw data is a single line for one trace, or a min-max band across repeats when there
    are several. Labels are emitted only when ``label_raw`` so multi-axis figures (broken /
    inset) don't get duplicate legend entries.
    """
    if len(traces) > 1:
        matrix = _stack(traces)
        xs = np.arange(matrix.shape[1])
        ax.fill_between(
            xs,
            matrix.min(axis=0),
            matrix.max(axis=0),
            color=_C_RAW,
            alpha=0.30,
            lw=0,
            zorder=1,
            label=("min-max (repeats)" if label_raw else None),
        )
    else:
        t = traces[0]
        ax.plot(
            np.arange(t.size),
            t,
            "-",
            lw=0.8,
            alpha=0.85,
            color=_C_RAW,
            zorder=1,
            label=("per-frame" if label_raw else None),
        )
    ax.plot(
        np.arange(smooth.size),
        smooth,
        "-",
        lw=2.0,
        color=_C_SMOOTH,
        zorder=3,
        label=("rolling median" if label_raw else None),
    )
    ax.axvspan(
        0,
        cutoff,
        color=_C_WARM,
        alpha=0.08,
        zorder=0,
        label=(f"warmup [0,{cutoff})" if label_raw else None),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "shader_id",
        type=str,
        help="Shadertoy id = a subdirectory of slangtoys/ (e.g. '7fBSWy').",
    )
    p.add_argument("--time", type=float, default=0.0, help="Fixed iTime (default 0).")
    p.add_argument(
        "-n",
        "--num-frames",
        type=int,
        default=1000,
        help="Frames per trace (default 1000).",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of traces (cooldown before each).",
    )
    p.add_argument(
        "--cooldown",
        type=float,
        default=120.0,
        help="Idle seconds before every trace so the GPU starts cold "
        "(default 120; use a small value to validate).",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--iframe", type=int, default=0, help="Fixed iFrame (default 0).")
    p.add_argument(
        "--warmup-cutoff",
        type=int,
        default=50,
        help="Frame index splitting 'warmup' from 'steady state' for the stats "
        "(default 50).",
    )
    # Plotting-only knobs (do not affect the measurement).
    p.add_argument(
        "--smooth-window",
        type=int,
        default=15,
        help="[plot] Rolling-median window in frames for the trace overlay (default 15).",
    )
    p.add_argument(
        "--ignore-first",
        type=int,
        default=10,
        help="[plot] Frames excluded when auto-computing the clipped y-range "
        "(the initial transient; default 10).",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="0 = render all N frames in one profiler window; >0 = render in chunks "
        "(for very large N / driver safety).",
    )
    p.add_argument(
        "--no-prewarm",
        action="store_true",
        help="Skip the untimed pipeline pre-warm render (includes the one-time "
        "compile/upload cost in frame 0 of the first trace).",
    )
    # GPU monitoring (opt-in; zero overhead when absent — no subprocess is launched).
    p.add_argument(
        "--gpu-monitor",
        action="store_true",
        help="Record GPU clocks / throttle / util / temp / power in a separate process "
        "(gpu_monitor.py) throughout cooldown+render, and emit the timeline plots. "
        "Off by default so the experiment carries no monitoring overhead.",
    )
    p.add_argument(
        "--gpu-sample-interval-ms",
        type=float,
        default=5.0,
        help="[--gpu-monitor] NVML sampling interval in ms (default 5).",
    )
    p.add_argument(
        "--gpu-device-index",
        type=int,
        default=0,
        help="[--gpu-monitor] NVML device index to sample (default 0).",
    )
    p.add_argument(
        "--gpu-zoom-pad-frac",
        type=float,
        default=0.5,
        help="[--gpu-monitor] Padding around each render window in the render-zoom plot, "
        "as a fraction of the window width (default 0.5; captures the post-submit GPU "
        "drain burst).",
    )
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _capture_trace(
    *, renderer: Any, uniforms: dict[str, Any], device: Any, num_frames: int, chunk: int
) -> list[float]:
    """Render ``num_frames`` at fixed uniforms; return per-frame GPU durations (ms)."""
    if chunk <= 0 or chunk >= num_frames:
        return _measure_renderer_step(
            renderer=renderer,
            uniforms=uniforms,
            device=device,
            measurement_frames=num_frames,
        )
    durations: list[float] = []
    remaining = num_frames
    while remaining > 0:
        this = min(chunk, remaining)
        durations.extend(
            _measure_renderer_step(
                renderer=renderer,
                uniforms=uniforms,
                device=device,
                measurement_frames=this,
            )
        )
        remaining -= this
    return durations


def _cooldown(seconds: float) -> None:
    if seconds <= 0:
        return
    print(f"    cooling down {seconds:g}s (GPU idle) ...", flush=True)
    time.sleep(seconds)


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def _scope_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "var": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "cv": float("nan"),
        }
    mean = float(np.mean(values))
    std = float(np.std(values))  # population std
    return {
        "n": int(values.size),
        "mean": mean,
        "std": std,
        "var": std * std,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "cv": (std / mean) if mean else float("nan"),
    }


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def _write_frametimes(path: Path, traces: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["repeat", "frame_index", "frametime_ms"])
        for r, trace in enumerate(traces):
            for i, ms in enumerate(trace):
                w.writerow([r, i, f"{ms:.6f}"])


def _write_summary(path: Path, traces: list[list[float]], cutoff: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "repeat",
                "scope",
                "n_frames",
                "mean_ms",
                "std_ms",
                "var_ms2",
                "min_ms",
                "max_ms",
                "cv",
            ]
        )

        def _row(label: Any, scope: str, s: dict[str, float]) -> None:
            w.writerow(
                [
                    label,
                    scope,
                    s["n"],
                    f"{s['mean']:.6f}",
                    f"{s['std']:.6f}",
                    f"{s['var']:.6f}",
                    f"{s['min']:.6f}",
                    f"{s['max']:.6f}",
                    f"{s['cv']:.6f}",
                ]
            )

        warm_all, steady_all, all_all = [], [], []
        for r, trace in enumerate(traces):
            arr = np.asarray(trace, dtype=np.float64)
            warm, steady = arr[:cutoff], arr[cutoff:]
            _row(r, "warmup", _scope_stats(warm))
            _row(r, "steady", _scope_stats(steady))
            _row(r, "all", _scope_stats(arr))
            warm_all.append(warm)
            steady_all.append(steady)
            all_all.append(arr)
        if len(traces) > 1:
            _row("pooled", "warmup", _scope_stats(np.concatenate(warm_all)))
            _row("pooled", "steady", _scope_stats(np.concatenate(steady_all)))
            _row("pooled", "all", _scope_stats(np.concatenate(all_all)))


def _write_per_index(path: Path, matrix: np.ndarray) -> None:
    """matrix: (repeats, n_frames) -> per-index mean/std/min/max across repeats."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_index", "mean_ms", "std_ms", "min_ms", "max_ms"])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        mn = matrix.min(axis=0)
        mx = matrix.max(axis=0)
        for i in range(matrix.shape[1]):
            w.writerow(
                [i, f"{mean[i]:.6f}", f"{std[i]:.6f}", f"{mn[i]:.6f}", f"{mx[i]:.6f}"]
            )


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
# The trace plots (clipped + log, with the rolling-median overlay and min-max band) are
# shared with replot_frametimes.py; only the steady-state histogram is local here.
def _plot_steady_hist(
    path: Path, traces: list[np.ndarray], *, cutoff: int, shader_id: str
) -> None:
    steady = np.concatenate([np.asarray(t, dtype=np.float64)[cutoff:] for t in traces])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(steady, bins=60, color=_C_MEAN, alpha=0.85)
    mean = float(steady.mean())
    std = float(steady.std())
    ax.axvline(
        mean,
        ls="--",
        color=_C_SMOOTH,
        lw=1.5,
        label=f"mean {mean:.3f} ms\nstd {std:.4f} ms\ncv {std / mean:.3%}",
    )
    ax.set_xlabel("steady-state render time (ms)")
    ax.set_ylabel("count")
    ax.set_title(
        f"Steady-state frametime distribution — {shader_id} (frames >= {cutoff})"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_clipped(path, traces, smooth, *, lo, hi, cutoff, steady_mean, title):
    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_raw_layers(ax, traces, smooth, cutoff)
    ax.axhline(
        steady_mean,
        ls="--",
        lw=1.0,
        color=_C_STEADY,
        label=f"steady mean ({steady_mean:.3f} ms)",
    )

    # Off-scale (above hi) frames: mark at the top edge + annotate.
    pooled = np.concatenate(traces)
    off = pooled[pooled > hi]
    if off.size:
        # place markers at the frame indices of the first trace that are off-scale
        for t in traces:
            idx = np.where(t > hi)[0]
            ax.plot(
                idx,
                np.full(idx.size, hi),
                "^",
                ms=6,
                color=_C_OFF,
                clip_on=False,
                zorder=5,
            )
        ax.annotate(
            f"{off.size} frame(s) off-scale\n(max {off.max():.1f} ms)",
            xy=(0.015, 0.96),
            xycoords="axes fraction",
            va="top",
            ha="left",
            fontsize=9,
            color=_C_OFF,
            bbox=dict(boxstyle="round", fc="white", ec=_C_OFF, alpha=0.9),
        )
    ax.set_ylim(lo, hi)
    ax.set_xlabel("frame index")
    ax.set_ylabel("render time (ms)")
    ax.set_title(f"{title} — clipped to steady band")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_log(path, traces, smooth, *, cutoff, steady_mean, title):
    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_raw_layers(ax, traces, smooth, cutoff)
    ax.axhline(
        steady_mean,
        ls="--",
        lw=1.0,
        color=_C_STEADY,
        label=f"steady mean ({steady_mean:.3f} ms)",
    )
    ax.set_yscale("log")
    ax.set_xlabel("frame index")
    ax.set_ylabel("render time (ms, log)")
    ax.set_title(f"{title} — log y")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# GPU monitor (separate process)
# --------------------------------------------------------------------------- #
class _GpuMonitor:
    """Handle to the gpu_monitor.py subprocess sampling NVML alongside the render."""

    def __init__(self, proc: subprocess.Popen, metrics_csv: Path, stop_file: Path):
        self.proc = proc
        self.metrics_csv = metrics_csv
        self.stop_file = stop_file

    def stop(self, timeout: float = 5.0) -> None:
        """Signal a clean exit via the stop-file, then wait / terminate as fallback."""
        try:
            self.stop_file.touch()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            self.stop_file.unlink()
        except OSError:
            pass


def _start_gpu_monitor(
    out_dir: Path, *, interval_ms: float, device_index: int
) -> _GpuMonitor | None:
    """Launch gpu_monitor.py as its own OS process. Returns None if it fails to start."""
    script = _THIS_DIR / "gpu_monitor.py"
    metrics_csv = out_dir / "gpu_metrics.csv"
    stop_file = out_dir / ".monitor_stop"
    if stop_file.exists():
        stop_file.unlink()
    cmd = [
        sys.executable,
        str(script),
        "--out",
        str(metrics_csv),
        "--interval-ms",
        str(interval_ms),
        "--device-index",
        str(device_index),
        "--stop-file",
        str(stop_file),
    ]
    print(
        f"  starting GPU monitor (every {interval_ms:g} ms, device {device_index}) ..."
    )
    proc = subprocess.Popen(cmd)
    time.sleep(0.3)  # let NVML init + the first samples land before we cool / render
    if proc.poll() is not None:
        print(
            "  WARNING: GPU monitor exited immediately; continuing without GPU metrics"
        )
        return None
    return _GpuMonitor(proc, metrics_csv, stop_file)


def _write_monitor_windows(path: Path, windows: list[dict[str, float]]) -> None:
    """Per-repeat cooldown/render epoch bounds so the plot can align to the metrics."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["repeat", "cooldown_start_epoch", "render_start_epoch", "render_end_epoch"]
        )
        for win in windows:
            w.writerow(
                [
                    int(win["repeat"]),
                    f"{win['cooldown_start_epoch']:.6f}",
                    f"{win['render_start_epoch']:.6f}",
                    f"{win['render_end_epoch']:.6f}",
                ]
            )


_GPU_NUM_COLS = [
    "epoch",
    "sm_mhz",
    "mem_mhz",
    "gfx_mhz",
    "util_gpu",
    "util_mem",
    "temp_c",
    "power_w",
    "pstate",
    "throttle_bits",
]


def _load_gpu_metrics(path: Path) -> dict[str, Any]:
    """Read gpu_metrics.csv -> numeric columns as float arrays (blanks -> NaN)."""
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def _col(name: str) -> np.ndarray:
        out = np.empty(len(rows), dtype=np.float64)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r.get(name, "") or "nan")
            except ValueError:
                out[i] = np.nan
        return out

    data: dict[str, Any] = {name: _col(name) for name in _GPU_NUM_COLS}
    data["throttle_reasons"] = [r.get("throttle_reasons", "") for r in rows]
    return data


def _shade_render_regions(ax, windows, t0: float, *, label: bool = True) -> None:
    """Shade each render window + draw its start/end lines on the shared time axis."""
    for i, win in enumerate(windows):
        s = win["render_start_epoch"] - t0
        e = win["render_end_epoch"] - t0
        ax.axvspan(
            s,
            e,
            color=_C_REGION,
            alpha=0.10,
            lw=0,
            zorder=0,
            label=("render window" if (label and i == 0) else None),
        )
        ax.axvline(s, color=_C_REGION, ls="--", lw=0.8, alpha=0.7, zorder=1)
        ax.axvline(e, color=_C_REGION, ls="--", lw=0.8, alpha=0.7, zorder=1)


def _plot_gpu_timeline(
    path: Path,
    gpu: dict[str, Any],
    windows: list[dict[str, float]],
    np_traces: list[np.ndarray],
    *,
    cutoff: int,
    ignore_first: int,
    shader_id: str,
) -> None:
    """Render-time trace stacked above SM/memory clocks on a shared wall-clock axis."""
    epoch = gpu["epoch"]
    if epoch.size == 0 or not windows:
        return
    t0 = float(np.nanmin(epoch))
    rel = epoch - t0

    fig, (ax_top, ax_clk) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(12, 7.5),
        gridspec_kw={"height_ratios": [1.0, 1.5]},
    )

    # Top: per-frame render time, frames even-spread across each recorded render window.
    matrix = _stack(np_traces)
    lo, hi = _fine_band(matrix, ignore_first, None, None)
    for r, trace in enumerate(np_traces):
        if r >= len(windows):
            break
        s = windows[r]["render_start_epoch"] - t0
        e = windows[r]["render_end_epoch"] - t0
        xs = np.linspace(s, e, trace.size) if trace.size > 1 else np.array([s])
        ax_top.plot(
            xs,
            trace,
            "-",
            lw=0.7,
            alpha=0.85,
            color=_C_RAW,
            label=("per-frame render time" if r == 0 else None),
        )
    steady_mean = float(matrix[:, cutoff:].mean())
    ax_top.axhline(
        steady_mean,
        ls="--",
        lw=1.0,
        color=_C_STEADY,
        label=f"steady mean ({steady_mean:.3f} ms)",
    )
    ax_top.set_ylim(lo, hi)
    ax_top.set_ylabel("render time (ms)")
    ax_top.set_title(f"GPU clocks vs render time — {shader_id}")
    _shade_render_regions(ax_top, windows, t0)
    ax_top.legend(frameon=False, fontsize=8, loc="upper right")

    # Bottom: SM (+graphics) clock on the left axis, memory clock on a separate right axis.
    ax_mem = ax_clk.twinx()
    ax_mem.grid(False)
    ax_clk.plot(
        rel, gpu["sm_mhz"], "-", lw=1.0, color=_C_SM, marker=".", ms=2, label="SM clock"
    )
    ax_clk.plot(
        rel,
        gpu["gfx_mhz"],
        "--",
        lw=0.8,
        color=_C_GFX,
        alpha=0.7,
        label="graphics clock",
    )
    ax_mem.plot(
        rel,
        gpu["mem_mhz"],
        "-",
        lw=1.0,
        color=_C_MEM,
        marker=".",
        ms=2,
        label="memory clock",
    )
    _shade_render_regions(ax_clk, windows, t0, label=False)
    ax_clk.set_xlabel("time since monitor start (s)")
    ax_clk.set_ylabel("SM / graphics clock (MHz)", color=_C_SM)
    ax_mem.set_ylabel("memory clock (MHz)", color=_C_MEM)
    ax_clk.tick_params(axis="y", colors=_C_SM)
    ax_mem.tick_params(axis="y", colors=_C_MEM)
    l1, la1 = ax_clk.get_legend_handles_labels()
    l2, la2 = ax_mem.get_legend_handles_labels()
    ax_clk.legend(l1 + l2, la1 + la2, frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_gpu_metrics_panels(
    path: Path,
    gpu: dict[str, Any],
    windows: list[dict[str, float]],
    *,
    shader_id: str,
) -> None:
    """Multi-panel timeline: clocks, util, temp+power, sample-Δt diagnostic, throttle."""
    epoch = gpu["epoch"]
    if epoch.size == 0:
        return
    t0 = float(np.nanmin(epoch))
    rel = epoch - t0

    fig, axes = plt.subplots(
        5,
        1,
        sharex=True,
        figsize=(12, 12),
        gridspec_kw={"height_ratios": [1.4, 1.0, 1.0, 1.0, 0.8]},
    )
    ax_clk, ax_util, ax_tp, ax_dt, ax_thr = axes

    # Clocks (SM/graphics left, memory right).
    ax_mem = ax_clk.twinx()
    ax_mem.grid(False)
    ax_clk.plot(
        rel, gpu["sm_mhz"], "-", lw=1.0, color=_C_SM, marker=".", ms=2, label="SM"
    )
    ax_clk.plot(
        rel, gpu["gfx_mhz"], "--", lw=0.8, color=_C_GFX, alpha=0.7, label="graphics"
    )
    ax_mem.plot(
        rel, gpu["mem_mhz"], "-", lw=1.0, color=_C_MEM, marker=".", ms=2, label="memory"
    )
    ax_clk.set_ylabel("SM / gfx (MHz)", color=_C_SM)
    ax_mem.set_ylabel("mem (MHz)", color=_C_MEM)
    ax_clk.tick_params(axis="y", colors=_C_SM)
    ax_mem.tick_params(axis="y", colors=_C_MEM)
    ax_clk.set_title(f"GPU metrics timeline — {shader_id}")
    l1, la1 = ax_clk.get_legend_handles_labels()
    l2, la2 = ax_mem.get_legend_handles_labels()
    ax_clk.legend(l1 + l2, la1 + la2, frameon=False, fontsize=8, loc="upper right")

    # Utilisation.
    ax_util.plot(rel, gpu["util_gpu"], "-", lw=1.0, color=_C_UTILG, label="GPU util %")
    ax_util.plot(rel, gpu["util_mem"], "-", lw=1.0, color=_C_UTILM, label="mem util %")
    ax_util.set_ylabel("utilisation (%)")
    ax_util.set_ylim(-2, 102)
    ax_util.legend(frameon=False, fontsize=8, loc="upper right")

    # Temperature + power.
    ax_pw = ax_tp.twinx()
    ax_pw.grid(False)
    ax_tp.plot(rel, gpu["temp_c"], "-", lw=1.0, color=_C_TEMP, label="temp")
    ax_pw.plot(rel, gpu["power_w"], "-", lw=1.0, color=_C_POWER, label="power")
    ax_tp.set_ylabel("temp (°C)", color=_C_TEMP)
    ax_pw.set_ylabel("power (W)", color=_C_POWER)
    ax_tp.tick_params(axis="y", colors=_C_TEMP)
    ax_pw.tick_params(axis="y", colors=_C_POWER)

    # Sample-spacing diagnostic: Δt between consecutive samples (flat == even sampling).
    if rel.size > 1:
        dt_ms = np.diff(rel) * 1000.0
        ax_dt.plot(rel[1:], dt_ms, "-", lw=0.7, color=_C_DT, alpha=0.8)
        med = float(np.nanmedian(dt_ms))
        ax_dt.axhline(
            med, ls="--", lw=1.0, color=_C_SMOOTH, label=f"median Δt {med:.2f} ms"
        )
        ax_dt.legend(frameon=False, fontsize=8, loc="upper right")
    ax_dt.set_ylabel("sample Δt (ms)")

    # Throttle-reason bitmask.
    ax_thr.step(rel, gpu["throttle_bits"], where="post", lw=1.0, color=_C_THR)
    ax_thr.set_ylabel("throttle bits")
    ax_thr.set_xlabel("time since monitor start (s)")

    for ax in (ax_clk, ax_util, ax_tp, ax_dt, ax_thr):
        _shade_render_regions(ax, windows, t0, label=False)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_gpu_render_zoom(
    path: Path,
    gpu: dict[str, Any],
    windows: list[dict[str, float]],
    *,
    shader_id: str,
    pad_frac: float = 0.5,
) -> None:
    """Zoom to each render window only: clocks (SM/mem) + utilisation, one column/repeat.

    A ``pad_frac`` margin around each window is included because the actual GPU-busy burst
    lands slightly after ``render_end`` (frames drain in the single ``device.wait()``).
    """
    epoch = gpu["epoch"]
    if epoch.size == 0 or not windows:
        return
    t0 = float(np.nanmin(epoch))
    rel = epoch - t0
    ncol = len(windows)

    fig, axes = plt.subplots(
        2,
        ncol,
        figsize=(6.5 * ncol, 7.0),
        squeeze=False,
        gridspec_kw={"height_ratios": [1.4, 1.0]},
    )
    for c, win in enumerate(windows):
        s = win["render_start_epoch"] - t0
        e = win["render_end_epoch"] - t0
        pad = pad_frac * max(e - s, 1e-3)
        x0, x1 = s - pad, e + pad
        mask = (rel >= x0) & (rel <= x1)

        ax_clk = axes[0][c]
        ax_util = axes[1][c]

        # Clocks: SM/graphics left, memory right (separate scale).
        ax_mem = ax_clk.twinx()
        ax_mem.grid(False)
        ax_clk.plot(
            rel[mask],
            gpu["sm_mhz"][mask],
            "-",
            lw=1.2,
            color=_C_SM,
            marker=".",
            ms=3,
            label="SM clock",
        )
        ax_clk.plot(
            rel[mask],
            gpu["gfx_mhz"][mask],
            "--",
            lw=0.9,
            color=_C_GFX,
            alpha=0.7,
            label="graphics clock",
        )
        ax_mem.plot(
            rel[mask],
            gpu["mem_mhz"][mask],
            "-",
            lw=1.2,
            color=_C_MEM,
            marker=".",
            ms=3,
            label="memory clock",
        )
        ax_clk.set_ylabel("SM / graphics clock (MHz)", color=_C_SM)
        ax_mem.set_ylabel("memory clock (MHz)", color=_C_MEM)
        ax_clk.tick_params(axis="y", colors=_C_SM)
        ax_mem.tick_params(axis="y", colors=_C_MEM)
        ax_clk.set_title(f"render {c}" if ncol > 1 else f"{shader_id} — render window")

        # Utilisation.
        ax_util.plot(
            rel[mask],
            gpu["util_gpu"][mask],
            "-",
            lw=1.2,
            color=_C_UTILG,
            marker=".",
            ms=3,
            label="GPU util %",
        )
        ax_util.plot(
            rel[mask],
            gpu["util_mem"][mask],
            "-",
            lw=1.2,
            color=_C_UTILM,
            marker=".",
            ms=3,
            label="mem util %",
        )
        ax_util.set_ylabel("utilisation (%)")
        ax_util.set_ylim(-2, 102)
        ax_util.set_xlabel("time since monitor start (s)")

        # Shade the exact render window on both panels.
        for ax in (ax_clk, ax_util):
            ax.axvspan(
                s,
                e,
                color=_C_REGION,
                alpha=0.12,
                lw=0,
                label=("render window" if ax is ax_clk else None),
            )
            ax.axvline(s, color=_C_REGION, ls="--", lw=0.9, alpha=0.8)
            ax.axvline(e, color=_C_REGION, ls="--", lw=0.9, alpha=0.8)
            ax.set_xlim(x0, x1)

        l1, la1 = ax_clk.get_legend_handles_labels()
        l2, la2 = ax_mem.get_legend_handles_labels()
        ax_clk.legend(l1 + l2, la1 + la2, frameon=False, fontsize=8, loc="upper right")
        ax_util.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle(f"GPU clocks + utilisation during rendering — {shader_id}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    n = int(args.num_frames)
    repeats = int(args.repeats)
    cutoff = max(0, min(int(args.warmup_cutoff), n - 1))

    config, shader_dir = validate_shader_assets(args.shader_id)

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = args.output or (
        _THIS_DIR / "output" / f"{args.shader_id}_t{args.time:g}_{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    uniforms = {
        "iResolution": (float(args.width), float(args.height), 1.0),
        "iTime": float(args.time),
        "iFrame": int(args.iframe),
        "iMouse": (0.0, 0.0, 0.0, 0.0),
    }

    print(f"Per-frame timing trace — {args.shader_id}")
    print(f"  iTime     : {args.time:g}  iFrame={args.iframe}")
    print(f"  resolution: {args.width}x{args.height}")
    print(f"  frames    : {n}  repeats={repeats}  warmup-cutoff={cutoff}")
    print(f"  cooldown  : {args.cooldown:g}s before every trace")
    print(
        f"  chunk     : {'single window' if args.chunk_size <= 0 else args.chunk_size}"
    )
    print(
        f"  plot      : smooth-window={args.smooth_window}  "
        f"ignore-first={args.ignore_first}"
    )
    print(f"  output    : {out_dir}")

    device = build_device(include_paths=[shader_dir])
    renderer = create_renderer_from_config(
        device, config, width=int(args.width), height=int(args.height)
    )

    # Optional GPU monitor: launched before pre-warm so it samples the whole timeline
    # (pre-warm + every cooldown + every render). Off by default -> no subprocess at all.
    monitor = None
    if args.gpu_monitor:
        monitor = _start_gpu_monitor(
            out_dir,
            interval_ms=float(args.gpu_sample_interval_ms),
            device_index=int(args.gpu_device_index),
        )

    # Force shader-pipeline + resource creation up front so the one-time compile/upload
    # cost is not counted as frame-0 warmup (the following cooldown re-cools the clocks).
    if not args.no_prewarm:
        print("  pre-warming pipeline (untimed render) ...")
        renderer.render(uniforms)
        device.wait()

    traces: list[list[float]] = []
    windows: list[dict[str, float]] = []
    try:
        for r in range(repeats):
            print(f"\n[trace {r + 1}/{repeats}]")
            cooldown_start = time.time()
            _cooldown(args.cooldown)
            render_start = time.time()
            t0 = time.perf_counter()
            trace = _capture_trace(
                renderer=renderer,
                uniforms=uniforms,
                device=device,
                num_frames=n,
                chunk=int(args.chunk_size),
            )
            dt = time.perf_counter() - t0
            render_end = time.time()
            arr = np.asarray(trace, dtype=np.float64)
            warm_mean = float(arr[:cutoff].mean()) if cutoff > 0 else float("nan")
            steady = arr[cutoff:]
            print(
                f"    captured {arr.size} frames in {dt:.1f}s  "
                f"warmup_mean={warm_mean:.4f}  steady_mean={steady.mean():.4f}  "
                f"steady_std={steady.std():.4f} ms"
            )
            traces.append(trace)
            windows.append(
                {
                    "repeat": r,
                    "cooldown_start_epoch": cooldown_start,
                    "render_start_epoch": render_start,
                    "render_end_epoch": render_end,
                }
            )
    finally:
        # Always stop the monitor (even on error) so it never lingers sampling forever.
        if monitor is not None:
            monitor.stop()

    # CSVs.
    np_traces = [np.asarray(t, dtype=np.float64) for t in traces]
    matrix = _stack(np_traces)
    _write_frametimes(out_dir / "frametimes.csv", traces)
    _write_summary(out_dir / "summary.csv", traces, cutoff)
    if repeats > 1:
        _write_per_index(out_dir / "per_index_summary.csv", matrix)

    # Trace plots (shared with replot_frametimes.py): clipped to the steady band, and
    # log y. The overlay is a rolling median (robust to the initial transient); with
    # several repeats the raw data becomes a min-max band.
    ignore_first = max(0, min(int(args.ignore_first), n - 1))
    smooth = _rolling_median(matrix.mean(axis=0), int(args.smooth_window))
    lo, hi = _fine_band(matrix, ignore_first, None, None)
    steady_mean = float(matrix[:, cutoff:].mean())
    title = f"Per-frame render time — {args.shader_id}"

    _apply_rc()
    _plot_clipped(
        out_dir / "frametime_clipped.png",
        np_traces,
        smooth,
        lo=lo,
        hi=hi,
        cutoff=cutoff,
        steady_mean=steady_mean,
        title=title,
    )
    _plot_log(
        out_dir / "frametime_log.png",
        np_traces,
        smooth,
        cutoff=cutoff,
        steady_mean=steady_mean,
        title=title,
    )
    _plot_steady_hist(
        out_dir / "steady_state_hist.png",
        np_traces,
        cutoff=cutoff,
        shader_id=args.shader_id,
    )

    # GPU timeline plots (only when the monitor ran and produced samples).
    gpu_names: list[str] = []
    metrics_csv = out_dir / "gpu_metrics.csv"
    if monitor is not None and metrics_csv.exists():
        _write_monitor_windows(out_dir / "monitor_windows.csv", windows)
        gpu = _load_gpu_metrics(metrics_csv)
        if gpu["epoch"].size:
            _plot_gpu_timeline(
                out_dir / "gpu_timeline.png",
                gpu,
                windows,
                np_traces,
                cutoff=cutoff,
                ignore_first=ignore_first,
                shader_id=args.shader_id,
            )
            _plot_gpu_metrics_panels(
                out_dir / "gpu_metrics_panels.png",
                gpu,
                windows,
                shader_id=args.shader_id,
            )
            _plot_gpu_render_zoom(
                out_dir / "gpu_render_zoom.png",
                gpu,
                windows,
                shader_id=args.shader_id,
                pad_frac=float(args.gpu_zoom_pad_frac),
            )
            gpu_names = [
                "gpu_metrics.csv",
                "monitor_windows.csv",
                "gpu_timeline.png",
                "gpu_metrics_panels.png",
                "gpu_render_zoom.png",
            ]
        else:
            print("  WARNING: GPU monitor produced no samples; skipping GPU plots")

    print("\nDone. Wrote:")
    names = ["frametimes.csv", "summary.csv"]
    if repeats > 1:
        names.append("per_index_summary.csv")
    names += [
        "frametime_clipped.png",
        "frametime_log.png",
        "steady_state_hist.png",
    ]
    names += gpu_names
    for name in names:
        print(f"  {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
