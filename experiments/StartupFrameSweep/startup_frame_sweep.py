"""Startup-frame sweep: how many GPU clock-ramp frames are needed for stable timing?

The evaluation pipeline discards ``startup_frames`` renders before the first timed
step so the GPU clocks ramp up. Too few and the first measured step is timed on a cold
GPU (inflated max / variance); too many wastes time every trial. This experiment sweeps
the startup-frame count and quantifies:

  1. First-step: min / max / mean / variance of the *first* trajectory step as a function
     of the startup-frame count. Hypothesis: more startup frames -> lower max & variance.
  2. Trajectory: min / max / mean / variance per step across the whole trajectory.
     Hypothesis: the first few steps run hot (high max/variance), decaying as the GPU
     warms.

By default it measures the **reference** shader (``measure_reference_performance``), not a
trained candidate: the reference-only path makes the swept startup frames the *only* GPU
warmer, avoiding the confound that ``evaluate_candidate.py`` always measures the reference
first (warming the GPU before a candidate's startup frames begin). A ``--cooldown`` sleep
runs before every measured run so the GPU starts cold each time — the sweep is only
meaningful if each run starts from the same cold state.

Each ``(startup value x repeat)`` pair is one run; per-step timing (mean/min/max/std over
the step's measurement frames) is collected and aggregated across repeats. Every repeat
measures the startup values in a *different randomized order* (``--seed`` controls it), so
the startup-frame effect is decoupled from position in the run sequence — a fixed order
would confound "few startup frames" with "measured while the machine was coldest overall".
All numbers land in CSVs; two figures visualize the two hypotheses. Raw per-run reports
are kept under ``output/<stamp>/raw/`` for reproducibility.

The device is built once and reused for every run — the cooldown ``time.sleep`` with no
submitted GPU work is what cools the GPU; a live-but-idle device does not keep clocks up.

Usage:
    uv run experiments/StartupFrameSweep/startup_frame_sweep.py RUN_DIR TRIAL_ID [options]

Examples:
    # RUN_DIR is the run root; TRIAL_ID is passed separately.
    # Fast validation (tiny cooldown, single repeat):
    uv run experiments/StartupFrameSweep/startup_frame_sweep.py \
        output/runs/7fBSWy_sceneProbe_2026-07-08_013603_69b2 trial_0023 \
        --startup-values 0,50 --repeats 1 --cooldown 2

    # Full sweep (the real, slow measurement run):
    uv run experiments/StartupFrameSweep/startup_frame_sweep.py \
        output/runs/7fBSWy_sceneProbe_2026-07-08_013603_69b2 trial_0023 \
        --startup-values 0,10,50,100,500 --repeats 3 --cooldown 120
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

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import wandb  # noqa: E402

from pipeline.config import (  # noqa: E402
    RenderConfig,
    _build_evaluation,
    _build_render,
)
from pipeline.evaluation_stage import (  # noqa: E402
    measure_reference_performance,
    run_evaluation,
)
from pipeline.runtime import build_device  # noqa: E402
from training_loop.trajectory import EvaluationTrajectory  # noqa: E402
from visualization.run_context import load_run_render_context  # noqa: E402
from visualization.surrogates import load_surrogate  # noqa: E402

DEFAULT_STARTUP_VALUES = [0, 10, 50, 100, 500]

# A small, distinct-enough palette for up to a handful of startup values.
_PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]


# --------------------------------------------------------------------------- #
# CLI + config
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path, help="Path to the run directory.")
    p.add_argument(
        "trial_id",
        type=str,
        help="Trial id (used to resolve the shader/config; the candidate is only "
        "evaluated in --target candidate).",
    )
    p.add_argument(
        "--startup-values",
        type=str,
        default=",".join(str(v) for v in DEFAULT_STARTUP_VALUES),
        help="Comma-separated startup-frame counts to sweep. "
        f"Default: {','.join(str(v) for v in DEFAULT_STARTUP_VALUES)}.",
    )
    p.add_argument("--measurement-frames", type=int, default=10)
    p.add_argument("--warmup-per-step", type=int, default=0)
    p.add_argument(
        "--repeats", type=int, default=3, help="Runs per startup value (default 3)."
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for the per-repeat run-order shuffle (default 0). Each repeat "
        "measures the startup values in a different randomized order so the "
        "startup-frame effect is decoupled from position in the sequence.",
    )
    p.add_argument(
        "--cooldown",
        type=float,
        default=120.0,
        help="Idle seconds before every measured run so the GPU starts cold "
        "(default 120; use a small value to validate the script).",
    )
    p.add_argument(
        "--target",
        choices=["reference", "candidate"],
        default="reference",
        help="'reference' sweeps the reference frame budget (no candidate, no warming "
        "confound; default). 'candidate' sweeps the candidate startup_frames via "
        "run_evaluation with one reference measured up front (carries the confound).",
    )
    p.add_argument(
        "--metric",
        choices=[
            "mse_gpu",
            "mse_cpu",
            "rmse_gpu",
            "rmse_cpu",
            "mrse_gpu",
            "mrse_cpu",
            "flip_gpu",
            "flip_cpu",
        ],
        default=None,
        help="Correctness metric (candidate target only). Default: the run's own.",
    )
    p.add_argument("--trajectory", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


def _parse_startup_values(raw: str) -> list[int]:
    values = [int(tok) for tok in raw.split(",") if tok.strip()]
    if not values:
        raise ValueError("--startup-values produced an empty list")
    if any(v < 0 for v in values):
        raise ValueError("startup values must be >= 0")
    return values


def _load_trajectory(path: Path) -> EvaluationTrajectory:
    payload = json.loads(path.read_text(encoding="utf-8"))
    uniforms = payload.get("uniforms")
    if not isinstance(uniforms, list) or not uniforms:
        raise ValueError(f"Trajectory file {path} has no non-empty 'uniforms' list.")
    return EvaluationTrajectory(uniforms=[dict(u) for u in uniforms])


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _normalize_steps_from_reference(perf: Any) -> list[dict[str, float]]:
    """ReferencePerformance.steps -> list of {mean,min,max,std}."""
    return [
        {
            "mean": float(s["mean_ms"]),
            "min": float(s["min_ms"]),
            "max": float(s["max_ms"]),
            "std": float(s["std_ms"]),
        }
        for s in perf.steps
    ]


def _normalize_steps_from_history(
    history: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """EvaluationResult.performance_history -> list of {mean,min,max,std} (inference)."""
    return [
        {
            "mean": float(h["perf/inference/mean_ms"]),
            "min": float(h["perf/inference/min_ms"]),
            "max": float(h["perf/inference/max_ms"]),
            "std": float(h["perf/inference/std_ms"]),
        }
        for h in history
    ]


def _cooldown(seconds: float) -> None:
    if seconds <= 0:
        return
    print(f"    cooling down {seconds:g}s (GPU idle) ...", flush=True)
    time.sleep(seconds)


def _measure_reference_run(
    *,
    device: Any,
    ctx: Any,
    render: RenderConfig,
    base_eval_cfg: Any,
    trajectory: EvaluationTrajectory,
    startup: int,
    warmup: int,
    frames: int,
    raw_path: Path,
) -> list[dict[str, float]]:
    eval_cfg = dataclasses.replace(
        base_eval_cfg,
        correctness_resolution=None,
        reference=dataclasses.replace(
            base_eval_cfg.reference,
            startup_frames=startup,
            warmup_per_step=warmup,
            measurement_frames=frames,
        ),
    )
    perf = measure_reference_performance(
        device=device,
        shader_config=ctx.shader_config,
        canonical_shader_path=Path(ctx.canonical_shader_path),
        render=render,
        eval_config=eval_cfg,
        trajectory=trajectory,
        output_path=raw_path,
    )
    return _normalize_steps_from_reference(perf)


def _measure_candidate_run(
    *,
    device: Any,
    ctx: Any,
    render: RenderConfig,
    base_eval_cfg: Any,
    trajectory: EvaluationTrajectory,
    startup: int,
    warmup: int,
    frames: int,
    reference_performance: Any,
    attach_inference: Callable[[Any], None],
    out_dir: Path,
) -> list[dict[str, float]]:
    eval_cfg = dataclasses.replace(
        base_eval_cfg,
        correctness_resolution=None,
        startup_frames=startup,
        warmup_per_step=warmup,
        measurement_frames=frames,
        save_reference_image=False,
        save_inference_image=False,
    )
    run = wandb.init(mode="disabled", project="startup-frame-sweep", reinit=True)
    try:
        result = run_evaluation(
            device=device,
            shader_config=ctx.shader_config,
            canonical_shader_path=Path(ctx.canonical_shader_path),
            inference_shader_path=Path(ctx.inference_shader_path),
            render=render,
            eval_config=eval_cfg,
            trajectory=trajectory,
            attach_inference=attach_inference,
            output_dir=out_dir,
            wandb_run=run,
            eval_run_name=ctx.trial_id,
            reference_performance=reference_performance,
        )
    finally:
        run.finish()
    return _normalize_steps_from_history(result.performance_history)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _aggregate_step(step_records: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate the same step index across repeats (equal group size n=frames).

    Pooled variance via the law of total variance for equal-sized groups:
        var = mean(std_i**2) + var(mean_i)   (population variance of the means).
    """
    means = np.array([r["mean"] for r in step_records], dtype=np.float64)
    mins = np.array([r["min"] for r in step_records], dtype=np.float64)
    maxs = np.array([r["max"] for r in step_records], dtype=np.float64)
    stds = np.array([r["std"] for r in step_records], dtype=np.float64)
    within = float(np.mean(stds**2))
    between = float(np.var(means))  # population var (ddof=0)
    pooled_var = within + between
    return {
        "mean": float(np.mean(means)),
        "min": float(np.min(mins)),
        "max": float(np.max(maxs)),
        "var": pooled_var,
        "std": math.sqrt(pooled_var),
    }


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def _write_first_step_per_run(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "target",
                "startup_frames",
                "repeat",
                "min_ms",
                "max_ms",
                "mean_ms",
                "std_ms",
                "var_ms2",
            ]
        )
        for rec in records:
            s0 = rec["steps"][0]
            w.writerow(
                [
                    rec["target"],
                    rec["startup"],
                    rec["repeat"],
                    f"{s0['min']:.6f}",
                    f"{s0['max']:.6f}",
                    f"{s0['mean']:.6f}",
                    f"{s0['std']:.6f}",
                    f"{s0['std'] ** 2:.6f}",
                ]
            )


def _write_first_step_summary(
    path: Path,
    target: str,
    per_startup: dict[int, dict[str, float]],
    n_runs: int,
    frames: int,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "target",
                "startup_frames",
                "n_runs",
                "n_frames_total",
                "min_ms",
                "max_ms",
                "mean_ms",
                "pooled_var_ms2",
                "pooled_std_ms",
            ]
        )
        for startup in sorted(per_startup):
            a = per_startup[startup]
            w.writerow(
                [
                    target,
                    startup,
                    n_runs,
                    n_runs * frames,
                    f"{a['min']:.6f}",
                    f"{a['max']:.6f}",
                    f"{a['mean']:.6f}",
                    f"{a['var']:.6f}",
                    f"{a['std']:.6f}",
                ]
            )


def _write_trajectory_summary(
    path: Path, per_startup_steps: dict[int, list[dict[str, float]]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["startup_frames", "step", "min_ms", "max_ms", "mean_ms", "pooled_var_ms2"]
        )
        for startup in sorted(per_startup_steps):
            for i, a in enumerate(per_startup_steps[startup]):
                w.writerow(
                    [
                        startup,
                        i + 1,
                        f"{a['min']:.6f}",
                        f"{a['max']:.6f}",
                        f"{a['mean']:.6f}",
                        f"{a['var']:.6f}",
                    ]
                )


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


def _plot_first_step_vs_startup(
    path: Path,
    startups: list[int],
    per_startup: dict[int, dict[str, float]],
    records: list[dict[str, Any]],
    target: str,
) -> None:
    x = np.arange(len(startups))
    means = np.array([per_startup[s]["mean"] for s in startups])
    mins = np.array([per_startup[s]["min"] for s in startups])
    maxs = np.array([per_startup[s]["max"] for s in startups])
    variances = np.array([per_startup[s]["var"] for s in startups])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 5))

    axA.fill_between(x, mins, maxs, alpha=0.18, color=_PALETTE[0], label="min–max")
    axA.plot(x, means, "-o", color=_PALETTE[0], label="mean")
    # Per-repeat first-step means as scatter (small jitter for visibility).
    for rec in records:
        xi = startups.index(rec["startup"])
        axA.scatter(
            xi, rec["steps"][0]["mean"], s=18, color=_PALETTE[3], zorder=3, alpha=0.7
        )
    axA.scatter([], [], s=18, color=_PALETTE[3], label="per-repeat mean")
    axA.set_xticks(x)
    axA.set_xticklabels([str(s) for s in startups])
    axA.set_xlabel("startup frames")
    axA.set_ylabel("first-step render time (ms)")
    axA.set_title("First-step time vs startup frames")
    axA.legend(frameon=False)

    axB.plot(x, variances, "-o", color=_PALETTE[1])
    axB.set_xticks(x)
    axB.set_xticklabels([str(s) for s in startups])
    axB.set_xlabel("startup frames")
    axB.set_ylabel("first-step pooled variance (ms²)")
    axB.set_title("First-step variance vs startup frames")

    fig.suptitle(f"Startup-frame sweep — first step ({target})")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_trajectory(
    path: Path,
    startups: list[int],
    per_startup_steps: dict[int, list[dict[str, float]]],
    target: str,
) -> None:
    n = len(startups)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(10, 2.4 * n), squeeze=False)
    for row, startup in enumerate(startups):
        ax = axes[row][0]
        steps = per_startup_steps[startup]
        xs = np.arange(1, len(steps) + 1)
        mean = np.array([s["mean"] for s in steps])
        lo = np.array([s["min"] for s in steps])
        hi = np.array([s["max"] for s in steps])
        var = np.array([s["var"] for s in steps])

        ax.fill_between(xs, lo, hi, alpha=0.18, color=_PALETTE[0])
        ax.plot(xs, mean, "-", color=_PALETTE[0], label="mean (min–max band)")
        ax.set_ylabel("time (ms)")
        ax.set_title(f"startup = {startup}")

        axv = ax.twinx()
        axv.plot(xs, var, "--", color=_PALETTE[1], alpha=0.8, label="variance")
        axv.set_ylabel("var (ms²)", color=_PALETTE[1])
        axv.tick_params(axis="y", labelcolor=_PALETTE[1])
        axv.grid(False)
        if row == 0:
            lines = ax.get_lines() + axv.get_lines()
            ax.legend(
                lines,
                [ln.get_label() for ln in lines],
                frameon=False,
                loc="upper right",
                fontsize=8,
            )

    axes[-1][0].set_xlabel("trajectory step")
    fig.suptitle(f"Per-step timing across trajectory ({target})")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_trajectory_overlay(
    path: Path,
    startups: list[int],
    per_startup_steps: dict[int, list[dict[str, float]]],
    target: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, startup in enumerate(startups):
        steps = per_startup_steps[startup]
        xs = np.arange(1, len(steps) + 1)
        mean = np.array([s["mean"] for s in steps])
        ax.plot(
            xs, mean, "-", color=_PALETTE[i % len(_PALETTE)], label=f"startup={startup}"
        )
    ax.set_xlabel("trajectory step")
    ax.set_ylabel("mean render time (ms)")
    ax.set_title(f"Per-step mean across trajectory — overlay ({target})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"ERROR: run dir not found: {run_dir}", file=sys.stderr)
        return 2

    startups = _parse_startup_values(args.startup_values)
    frames = int(args.measurement_frames)
    warmup = int(args.warmup_per_step)
    repeats = int(args.repeats)

    ctx = load_run_render_context(run_dir, trial_id=args.trial_id)
    resolved_config = json.loads(
        (run_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    cfg_render = _build_render(resolved_config.get("render", {}))
    cfg_eval = _build_evaluation(resolved_config.get("evaluation", {}))
    if args.metric is not None:
        cfg_eval = dataclasses.replace(cfg_eval, metric=args.metric)
    default_w, default_h = cfg_eval.correctness_resolution or (
        cfg_render.width,
        cfg_render.height,
    )
    render = RenderConfig(width=int(default_w), height=int(default_h))

    trajectory_path = args.trajectory or (run_dir / "trajectory.json")
    if not trajectory_path.is_file():
        print(f"ERROR: trajectory not found: {trajectory_path}", file=sys.stderr)
        return 2
    trajectory = _load_trajectory(trajectory_path)

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = args.output or (_THIS_DIR / "output" / f"{args.target}_{stamp}")
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Startup-frame sweep ({args.target})")
    print(f"  run       : {run_dir}")
    print(f"  trial     : {ctx.trial_id}  backend={ctx.backend}")
    print(f"  trajectory: {trajectory_path} ({len(trajectory)} steps)")
    print(f"  resolution: {render.width}x{render.height}")
    print(f"  startups  : {startups}")
    print(f"  frames/step={frames}  warmup/step={warmup}  repeats={repeats}")
    print(f"  order     : randomized per repeat (seed={args.seed})")
    print(f"  cooldown  : {args.cooldown:g}s before every run")
    print(f"  output    : {out_dir}")

    device = build_device(include_paths=[ctx.shader_dir])

    # Candidate target: measure the reference once up front and reuse it.
    reference_performance = None
    attach_inference: Callable[[Any], None] | None = None
    if args.target == "candidate":
        attach_inference = load_surrogate(
            ctx.backend, device=device, trial_dir=ctx.trial_dir
        ).attach
        ref_cfg = dataclasses.replace(cfg_eval, correctness_resolution=None)
        reference_performance = measure_reference_performance(
            device=device,
            shader_config=ctx.shader_config,
            canonical_shader_path=Path(ctx.canonical_shader_path),
            render=render,
            eval_config=ref_cfg,
            trajectory=trajectory,
            output_path=raw_dir / "reference_eval_report.json",
        )

    # Each repeat measures every startup value once, in a *different* randomized
    # order, so the startup-frame effect is decoupled from position in the run
    # sequence (a fixed order would confound "few startup frames" with "measured
    # while the machine was coldest overall").
    rng = random.Random(args.seed)
    records: list[dict[str, Any]] = []
    total = len(startups) * repeats
    idx = 0
    for repeat in range(repeats):
        order = list(startups)
        rng.shuffle(order)
        print(f"\n=== repeat {repeat}: order {order} ===")
        for startup in order:
            idx += 1
            print(f"\n[{idx}/{total}] startup={startup} repeat={repeat}")
            _cooldown(args.cooldown)
            if args.target == "reference":
                steps = _measure_reference_run(
                    device=device,
                    ctx=ctx,
                    render=render,
                    base_eval_cfg=cfg_eval,
                    trajectory=trajectory,
                    startup=startup,
                    warmup=warmup,
                    frames=frames,
                    raw_path=raw_dir / f"ref_s{startup}_r{repeat}.json",
                )
            else:
                steps = _measure_candidate_run(
                    device=device,
                    ctx=ctx,
                    render=render,
                    base_eval_cfg=cfg_eval,
                    trajectory=trajectory,
                    startup=startup,
                    warmup=warmup,
                    frames=frames,
                    reference_performance=reference_performance,
                    attach_inference=attach_inference,
                    out_dir=raw_dir / f"cand_s{startup}_r{repeat}",
                )
            s0 = steps[0]
            print(
                f"    first step: mean={s0['mean']:.4f} min={s0['min']:.4f} "
                f"max={s0['max']:.4f} std={s0['std']:.4f} ms"
            )
            records.append(
                {
                    "target": args.target,
                    "startup": startup,
                    "repeat": repeat,
                    "steps": steps,
                }
            )

    # Aggregate across repeats.
    per_startup_first: dict[int, dict[str, float]] = {}
    per_startup_steps: dict[int, list[dict[str, float]]] = {}
    n_steps = len(records[0]["steps"])
    for startup in startups:
        runs = [r for r in records if r["startup"] == startup]
        per_startup_first[startup] = _aggregate_step([r["steps"][0] for r in runs])
        per_startup_steps[startup] = [
            _aggregate_step([r["steps"][i] for r in runs]) for i in range(n_steps)
        ]

    # CSVs.
    _write_first_step_per_run(out_dir / "first_step_per_run.csv", records)
    _write_first_step_summary(
        out_dir / "first_step_summary.csv",
        args.target,
        per_startup_first,
        repeats,
        frames,
    )
    _write_trajectory_summary(out_dir / "trajectory_summary.csv", per_startup_steps)

    # Plots.
    _apply_rc()
    _plot_first_step_vs_startup(
        out_dir / "first_step_vs_startup.png",
        startups,
        per_startup_first,
        records,
        args.target,
    )
    _plot_trajectory(
        out_dir / "trajectory.png", startups, per_startup_steps, args.target
    )
    _plot_trajectory_overlay(
        out_dir / "trajectory_means_overlay.png",
        startups,
        per_startup_steps,
        args.target,
    )

    print("\nDone. Wrote:")
    for name in (
        "first_step_per_run.csv",
        "first_step_summary.csv",
        "trajectory_summary.csv",
        "first_step_vs_startup.png",
        "trajectory.png",
        "trajectory_means_overlay.png",
    ):
        print(f"  {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
