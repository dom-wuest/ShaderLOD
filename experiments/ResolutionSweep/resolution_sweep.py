"""Resolution sweep: how does evaluation resolution affect timing and error?

Re-evaluates the reference shader and one or more surrogate candidates (SR / MLP / LUT) at
a set of resolutions and records the timing and correctness statistics at each, to test:

  1. Lower resolution -> more measurement noise (both render time and error): fewer pixels
     and shorter GPU work make per-frame timing jitter and per-step error spread larger in
     relative terms.
  2. Speedup ratio changes at low resolution: at small framebuffers the GPU is not fully
     utilized, so both reference and candidate hit a fixed-cost floor and the
     candidate/reference render-time ratio shifts away from its high-res value.

The candidates and all settings come from a JSON config (the candidate list is open-ended).
All candidates must share the same ``shader_id`` so a single reference measurement per
resolution is a valid, shared speedup denominator; the identical trajectory is evaluated
for every candidate. This mirrors ``tools/evaluate_candidate.py`` but sweeps resolutions and
compares several candidates + the reference in one process (device built once).

Per (candidate, resolution) we run the same evaluation as the pipeline
(``run_evaluation``) and, once per resolution, ``measure_reference_performance``. The
per-step timing lists (``performance_history`` / ``ReferencePerformance.steps``) are the
noise source: within-step std over the identical measurement frames, and spread across the
trajectory steps.

Usage:
    uv run experiments/ResolutionSweep/resolution_sweep.py CONFIG.json [--output DIR]

See ``example.json`` for the config schema.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

import matplotlib.pyplot as plt
import numpy as np

import wandb

from adapter.BufferLUTAttachment import BufferLUTAttachment
from adapter.NeuralAttachment import NeuralAttachment
from lut_buffer import FillableBufferLUT
from pipeline.config import RenderConfig, _build_evaluation
from pipeline.evaluation_stage import (
    measure_reference_performance,
    run_evaluation,
)
from pipeline.runtime import build_device
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule
from training_loop.trajectory import EvaluationTrajectory
from visualization.run_context import load_run_render_context
from visualization.surrogates import load_surrogate


_THIS_DIR = Path(__file__).resolve().parent

matplotlib.use("Agg")

# Default 16:9 sweep spanning ~3.7M down to ~9k pixels so the low-res fixed-cost floor is
# visible in the time-vs-pixels curve. Overridable via the config's "resolutions".
DEFAULT_RESOLUTIONS = [
    {"label": "1440p", "width": 2560, "height": 1440},
    {"label": "1080p", "width": 1920, "height": 1080},
    {"label": "720p", "width": 1280, "height": 720},
    {"label": "480p", "width": 854, "height": 480},
    {"label": "360p", "width": 640, "height": 360},
    {"label": "240p", "width": 426, "height": 240},
    {"label": "144p", "width": 256, "height": 144},
    {"label": "72p", "width": 128, "height": 72},
]

_PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6"]
_REF_COLOR = "#555555"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "config", type=Path, help="Path to the JSON config (see example.json)."
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Default: <this-dir>/output/<timestamp>.",
    )
    return p.parse_args(argv)


def _load_trajectory(path: Path) -> EvaluationTrajectory:
    payload = json.loads(path.read_text(encoding="utf-8"))
    uniforms = payload.get("uniforms")
    if not isinstance(uniforms, list) or not uniforms:
        raise ValueError(f"Trajectory file {path} has no non-empty 'uniforms' list.")
    return EvaluationTrajectory(uniforms=[dict(u) for u in uniforms])


def _read_lut_sampling(trial_dir: Path) -> str:
    hparams_path = trial_dir / "hparams.json"
    if hparams_path.is_file():
        hparams = json.loads(hparams_path.read_text(encoding="utf-8"))
        return str(hparams.get("sampling", "linear")).strip().lower()
    return "linear"


def _build_attach_inference(
    *,
    backend: str,
    device: Any,
    trial_dir: Path,
    weights_override: Path | None,
    lut_override: Path | None,
) -> Callable[[FragmentRenderer], None]:
    """Per-backend ``attach_inference`` closure (mirrors evaluate_candidate)."""
    if weights_override is not None:
        module_dict = json.loads(weights_override.read_text(encoding="utf-8"))
        inference_module = InferenceModule(device, module_dict)

        def _attach_mlp(renderer: FragmentRenderer) -> None:
            renderer.attach(NeuralAttachment(inference_module, buffer_name="weights"))

        return _attach_mlp

    if lut_override is not None:
        fillable, mapping = FillableBufferLUT.load(device, lut_override)
        if mapping is None:
            raise ValueError(f"LUT artifact {lut_override} is missing the Mapping.")
        linear = _read_lut_sampling(trial_dir) == "linear"
        ro_lut = fillable.to_lerp_buffer_lut() if linear else fillable.to_buffer_lut()

        def _attach_lut(renderer: FragmentRenderer) -> None:
            renderer.attach(BufferLUTAttachment(ro_lut, mapping))

        return _attach_lut

    return load_surrogate(backend, device=device, trial_dir=trial_dir).attach


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def _timing_stats(steps: list[dict[str, float]]) -> dict[str, float]:
    """Derive timing stats from a per-step list of {mean,min,max,std}_ms."""
    means = np.array([s["mean"] for s in steps], dtype=np.float64)
    mins = np.array([s["min"] for s in steps], dtype=np.float64)
    maxs = np.array([s["max"] for s in steps], dtype=np.float64)
    stds = np.array([s["std"] for s in steps], dtype=np.float64)
    mean = float(np.mean(means))
    return {
        "time_mean_ms": mean,
        "time_min_ms": float(np.min(mins)),
        "time_max_ms": float(np.max(maxs)),
        "time_std_across_ms": float(np.std(means)),
        "time_within_std_ms": float(np.mean(stds)),
        "time_cov_within": float(np.mean(stds / np.maximum(means, 1e-12))),
        "time_cov_across": float(np.std(means) / mean) if mean > 0 else 0.0,
    }


def _steps_from_reference(perf: Any) -> list[dict[str, float]]:
    return [
        {
            "mean": float(s["mean_ms"]),
            "min": float(s["min_ms"]),
            "max": float(s["max_ms"]),
            "std": float(s["std_ms"]),
        }
        for s in perf.steps
    ]


def _steps_from_history(history: list[dict[str, Any]]) -> list[dict[str, float]]:
    return [
        {
            "mean": float(h["perf/inference/mean_ms"]),
            "min": float(h["perf/inference/min_ms"]),
            "max": float(h["perf/inference/max_ms"]),
            "std": float(h["perf/inference/std_ms"]),
        }
        for h in history
    ]


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _cooldown(seconds: float) -> None:
    if seconds and seconds > 0:
        print(f"    cooling down {seconds:g}s (GPU idle) ...", flush=True)
        time.sleep(seconds)


# --------------------------------------------------------------------------- #
# CSV / JSON output
# --------------------------------------------------------------------------- #
_CSV_FIELDS = [
    "label",
    "backend",
    "role",
    "res_label",
    "width",
    "height",
    "pixels",
    "repeat",
    "time_mean_ms",
    "time_min_ms",
    "time_max_ms",
    "time_std_across_ms",
    "time_within_std_ms",
    "time_cov_within",
    "time_cov_across",
    "speedup_ratio",
    "error_mean",
    "error_std",
    "error_min",
    "error_max",
    "error_cov",
]


def _write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = dict(row)
            for k, v in out.items():
                if isinstance(v, float):
                    out[k] = f"{v:.6g}"
            w.writerow(out)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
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


def _series_by_label(rows: list[dict[str, Any]], role: str) -> dict[str, list[dict]]:
    """Group rows of a given role by label, sorted by pixel count."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        if r["role"] != role:
            continue
        out.setdefault(r["label"], []).append(r)
    for label in out:
        out[label].sort(key=lambda r: r["pixels"])
    return out


def _color_for(idx: int) -> str:
    return _PALETTE[idx % len(_PALETTE)]


def _res_ticks(ax: plt.Axes, pixels: list[int], labels: list[str]) -> None:
    order = np.argsort(pixels)
    px = [pixels[i] for i in order]
    lb = [labels[i] for i in order]
    ax.set_xscale("log")
    ax.set_xticks(px)
    ax.set_xticklabels(lb, rotation=45, ha="right")
    ax.minorticks_off()


def _plot_timing(path: Path, rows: list[dict[str, Any]]) -> None:
    cand = _series_by_label(rows, "candidate")
    ref = _series_by_label(rows, "reference")
    all_labels = sorted(
        {r["res_label"]: r["pixels"] for r in rows}.items(), key=lambda kv: kv[1]
    )
    tick_labels = [k for k, _ in all_labels]
    tick_px = [v for _, v in all_labels]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))

    # (a) render time vs pixels (log-log) with min-max band.
    def _plot_time_series(name: str, series: list[dict], color: str) -> None:
        px = [r["pixels"] for r in series]
        mean = [r["time_mean_ms"] for r in series]
        lo = [r["time_min_ms"] for r in series]
        hi = [r["time_max_ms"] for r in series]
        ax1.fill_between(px, lo, hi, alpha=0.15, color=color)
        ax1.plot(px, mean, "-o", color=color, label=name, ms=4)

    for name, series in ref.items():
        _plot_time_series(
            f"ref ({name})" if name != "reference" else "reference", series, _REF_COLOR
        )
    for i, (name, series) in enumerate(cand.items()):
        _plot_time_series(name, series, _color_for(i))
    ax1.set_yscale("log")
    _res_ticks(ax1, tick_px, tick_labels)
    ax1.set_xlabel("resolution (pixels, log)")
    ax1.set_ylabel("render time (ms, log)")
    ax1.set_title("Render time vs resolution")
    ax1.legend(frameon=False, fontsize=8)

    # (b) speedup vs pixels.
    for i, (name, series) in enumerate(cand.items()):
        px = [r["pixels"] for r in series]
        sp = [r["speedup_ratio"] for r in series]
        ax2.plot(px, sp, "-o", color=_color_for(i), label=name, ms=4)
    ax2.axhline(1.0, color=_REF_COLOR, ls=":", lw=1)
    _res_ticks(ax2, tick_px, tick_labels)
    ax2.set_xlabel("resolution (pixels, log)")
    ax2.set_ylabel("speedup ratio (reference / candidate)")
    ax2.set_title("Speedup vs resolution")
    ax2.legend(frameon=False, fontsize=8)

    # (c) timing coefficient of variation vs pixels.
    for name, series in ref.items():
        px = [r["pixels"] for r in series]
        ax3.plot(
            px,
            [100 * r["time_cov_within"] for r in series],
            "-o",
            color=_REF_COLOR,
            label="reference (within-step)",
            ms=4,
        )
        ax3.plot(
            px,
            [100 * r["time_cov_across"] for r in series],
            "--",
            color=_REF_COLOR,
            alpha=0.6,
            label="reference (across-step)",
        )
    for i, (name, series) in enumerate(cand.items()):
        px = [r["pixels"] for r in series]
        c = _color_for(i)
        ax3.plot(
            px,
            [100 * r["time_cov_within"] for r in series],
            "-o",
            color=c,
            label=f"{name} (within-step)",
            ms=4,
        )
        ax3.plot(
            px,
            [100 * r["time_cov_across"] for r in series],
            "--",
            color=c,
            alpha=0.6,
            label=f"{name} (across-step)",
        )
    _res_ticks(ax3, tick_px, tick_labels)
    ax3.set_xlabel("resolution (pixels, log)")
    ax3.set_ylabel("timing CoV (%)")
    ax3.set_title("Timing noise vs resolution")
    ax3.legend(frameon=False, fontsize=7)

    fig.suptitle("Resolution sweep — timing")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_error(path: Path, rows: list[dict[str, Any]]) -> None:
    cand = _series_by_label(rows, "candidate")
    all_labels = sorted(
        {r["res_label"]: r["pixels"] for r in rows}.items(), key=lambda kv: kv[1]
    )
    tick_labels = [k for k, _ in all_labels]
    tick_px = [v for _, v in all_labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # (a) error mean +/- std band.
    for i, (name, series) in enumerate(cand.items()):
        px = [r["pixels"] for r in series]
        mean = np.array([r["error_mean"] for r in series])
        std = np.array([r["error_std"] for r in series])
        c = _color_for(i)
        ax1.fill_between(px, mean - std, mean + std, alpha=0.15, color=c)
        ax1.plot(px, mean, "-o", color=c, label=name, ms=4)
    _res_ticks(ax1, tick_px, tick_labels)
    ax1.set_xlabel("resolution (pixels, log)")
    ax1.set_ylabel("error mean (± std across steps)")
    ax1.set_title("Error vs resolution")
    ax1.legend(frameon=False, fontsize=8)

    # (b) error coefficient of variation.
    for i, (name, series) in enumerate(cand.items()):
        px = [r["pixels"] for r in series]
        ax2.plot(
            px,
            [100 * r["error_cov"] for r in series],
            "-o",
            color=_color_for(i),
            label=name,
            ms=4,
        )
    _res_ticks(ax2, tick_px, tick_labels)
    ax2.set_xlabel("resolution (pixels, log)")
    ax2.set_ylabel("error CoV (%)  [std/mean across steps]")
    ax2.set_title("Error noise vs resolution")
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("Resolution sweep — error")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.config.is_file():
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        return 2
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    candidates_cfg = cfg.get("candidates")
    if not isinstance(candidates_cfg, list) or not candidates_cfg:
        print("ERROR: config needs a non-empty 'candidates' list.", file=sys.stderr)
        return 2

    resolutions = cfg.get("resolutions") or DEFAULT_RESOLUTIONS
    startup_frames = int(cfg.get("startup_frames", 100))
    measurement_frames = int(cfg.get("measurement_frames", 200))
    warmup_per_step = int(cfg.get("warmup_per_step", 0))
    repeats = int(cfg.get("repeats", 1))
    cooldown = float(cfg.get("cooldown", 0.0))
    seed = int(cfg.get("seed", 0))

    # Resolve every candidate's replay context; require a shared shader_id.
    contexts = []
    for c in candidates_cfg:
        ctx = load_run_render_context(Path(c["run_dir"]), trial_id=c["trial_id"])
        contexts.append((c, ctx))
    shader_ids = {ctx.shader_id for _, ctx in contexts}
    if len(shader_ids) != 1:
        print(
            f"ERROR: candidates span multiple shader_ids {shader_ids}; a shared "
            "reference measurement is invalid.",
            file=sys.stderr,
        )
        return 2

    # Reference source: explicit reference_run, else the first candidate's run.
    ref_run = (
        Path(cfg["reference_run"])
        if cfg.get("reference_run")
        else Path(candidates_cfg[0]["run_dir"])
    )
    ref_ctx = load_run_render_context(
        ref_run, trial_id=cfg.get("reference_trial_id") or candidates_cfg[0]["trial_id"]
    )
    resolved_config = json.loads(
        (ref_run / "resolved_config.json").read_text(encoding="utf-8")
    )
    base_eval = _build_evaluation(resolved_config.get("evaluation", {}))
    metric = cfg.get("metric") or base_eval.metric

    trajectory_path = (
        Path(cfg["trajectory"])
        if cfg.get("trajectory")
        else (ref_run / "trajectory.json")
    )
    if not trajectory_path.is_file():
        print(f"ERROR: trajectory not found: {trajectory_path}", file=sys.stderr)
        return 2
    trajectory = _load_trajectory(trajectory_path)

    # One eval config, reused per resolution (render size varies).
    eval_config = dataclasses.replace(
        base_eval,
        metric=metric,
        correctness_resolution=None,
        startup_frames=startup_frames,
        warmup_per_step=warmup_per_step,
        measurement_frames=measurement_frames,
        save_reference_image=False,
        save_inference_image=False,
        reference=dataclasses.replace(
            base_eval.reference,
            startup_frames=startup_frames,
            warmup_per_step=warmup_per_step,
            measurement_frames=measurement_frames,
        ),
    )

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = args.output or (_THIS_DIR / "output" / stamp)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Resolution sweep")
    print(f"  reference : {ref_ctx.canonical_shader_path}")
    print(f"  candidates: {[c['label'] for c, _ in contexts]}")
    print(f"  trajectory: {trajectory_path} ({len(trajectory)} steps)")
    print(f"  metric    : {metric}")
    print(
        f"  budget    : startup={startup_frames} warmup={warmup_per_step} "
        f"frames={measurement_frames}  repeats={repeats}  cooldown={cooldown:g}s"
    )
    print(f"  resolutions: {[r['label'] for r in resolutions]}")
    print(f"  output    : {out_dir}")

    device = build_device(include_paths=[ref_ctx.shader_dir])

    # Build the attach closures once per candidate (device-bound).
    attach_by_label: dict[str, Callable[[FragmentRenderer], None]] = {}
    for c, ctx in contexts:
        attach_by_label[c["label"]] = _build_attach_inference(
            backend=ctx.backend,
            device=device,
            trial_dir=ctx.trial_dir,
            weights_override=Path(c["weights"]) if c.get("weights") else None,
            lut_override=Path(c["lut"]) if c.get("lut") else None,
        )

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # Work items: one reference + one per candidate, for each resolution. When
    # repeats>1 the (resolution, item) order is shuffled per repeat.
    for repeat in range(repeats):
        res_order = list(resolutions)
        if repeats > 1:
            rng.shuffle(res_order)
        print(
            f"\n=== repeat {repeat}: resolution order "
            f"{[r['label'] for r in res_order]} ==="
        )
        for res in res_order:
            w, h = int(res["width"]), int(res["height"])
            pixels = w * h
            render = RenderConfig(width=w, height=h)
            print(f"\n[{res['label']}] {w}x{h} ({pixels} px)  repeat={repeat}")

            _cooldown(cooldown)
            ref_perf = measure_reference_performance(
                device=device,
                shader_config=ref_ctx.shader_config,
                canonical_shader_path=Path(ref_ctx.canonical_shader_path),
                render=render,
                eval_config=eval_config,
                trajectory=trajectory,
                output_path=raw_dir / f"reference_{res['label']}_r{repeat}.json",
            )
            ref_stats = _timing_stats(_steps_from_reference(ref_perf))
            rows.append(
                {
                    "label": "reference",
                    "backend": "reference",
                    "role": "reference",
                    "res_label": res["label"],
                    "width": w,
                    "height": h,
                    "pixels": pixels,
                    "repeat": repeat,
                    **ref_stats,
                }
            )
            print(
                f"    reference: {ref_stats['time_mean_ms']:.4f} ms "
                f"(cov_within={100 * ref_stats['time_cov_within']:.2f}%)"
            )

            for c, ctx in contexts:
                label = c["label"]
                _cooldown(cooldown)
                run = wandb.init(
                    mode="disabled", project="resolution-sweep", reinit=True
                )
                try:
                    result = run_evaluation(
                        device=device,
                        shader_config=ref_ctx.shader_config,
                        canonical_shader_path=Path(ref_ctx.canonical_shader_path),
                        inference_shader_path=Path(
                            c["inference_shader"]
                            if c.get("inference_shader")
                            else ctx.inference_shader_path
                        ),
                        render=render,
                        eval_config=eval_config,
                        trajectory=trajectory,
                        attach_inference=attach_by_label[label],
                        output_dir=raw_dir / f"{label}_{res['label']}_r{repeat}",
                        wandb_run=run,
                        eval_run_name=f"{label}_{res['label']}",
                        reference_performance=ref_perf,
                    )
                finally:
                    run.finish()

                stats = _timing_stats(_steps_from_history(result.performance_history))
                err_mean = float(result.error_mean)
                err_cov = float(result.error_std) / err_mean if err_mean > 0 else 0.0
                rows.append(
                    {
                        "label": label,
                        "backend": ctx.backend,
                        "role": "candidate",
                        "res_label": res["label"],
                        "width": w,
                        "height": h,
                        "pixels": pixels,
                        "repeat": repeat,
                        **stats,
                        "speedup_ratio": float(result.speedup_ratio),
                        "error_mean": err_mean,
                        "error_std": float(result.error_std),
                        "error_min": float(result.error_min),
                        "error_max": float(result.error_max),
                        "error_cov": err_cov,
                    }
                )
                print(
                    f"    {label:<6}: {stats['time_mean_ms']:.4f} ms  "
                    f"speedup={result.speedup_ratio:.3f}x  "
                    f"{result.metric_name}={err_mean:.6g} "
                    f"(cov={100 * err_cov:.2f}%)"
                )

    # Persist results.
    _write_results_csv(out_dir / "results.csv", rows)
    (out_dir / "results.json").write_text(
        json.dumps(
            {"config": cfg, "metric": metric, "rows": rows}, indent=2, default=str
        ),
        encoding="utf-8",
    )

    # Plots (aggregate over repeats: average duplicate (label,res) rows if repeats>1).
    plot_rows = _aggregate_rows(rows) if repeats > 1 else rows
    _apply_rc()
    _plot_timing(out_dir / "timing.png", plot_rows)
    _plot_error(out_dir / "error.png", plot_rows)

    print("\nDone. Wrote:")
    for name in ("results.csv", "results.json", "timing.png", "error.png"):
        print(f"  {out_dir / name}")
    return 0


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean numeric columns over repeats, keyed by (label, res_label)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["label"], r["res_label"]), []).append(r)
    out: list[dict[str, Any]] = []
    for (_, _), grp in groups.items():
        base = dict(grp[0])
        for k, v in base.items():
            if isinstance(v, float):
                base[k] = float(np.mean([g[k] for g in grp if g.get(k) is not None]))
        base["repeat"] = -1
        out.append(base)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
