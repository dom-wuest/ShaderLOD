# StartupFrameSweep

**Question:** how many *startup frames* (GPU clock-ramp renders discarded before timed
measurement) does the evaluation pipeline need for stable render-time numbers?

The pipeline discards `startup_frames` renders before the first timed trajectory step so
the GPU clocks ramp up. Too few → the first measured step is timed on a cold GPU (inflated
max / variance). Too many → wasted time on every trial. This experiment sweeps the
startup-frame count and quantifies the effect.

## What it measures

- **First step vs startup frames** — min / max / mean / variance of the *first* trajectory
  step for each startup value. *Hypothesis: more startup frames → lower max & variance.*
- **Trajectory** — min / max / mean / variance per step across the whole trajectory.
  *Hypothesis: the first few steps run hot (high max/variance), decaying as the GPU warms.*

## How it works

- Default `--target reference` measures the **reference shader** via
  `measure_reference_performance`. Reference-only makes the swept startup frames the *only*
  GPU warmer, avoiding the confound in `tools/evaluate_candidate.py` (which always measures
  the reference first, warming the GPU before a candidate's startup frames begin).
- A `--cooldown` sleep runs **before every measured run** so the GPU starts cold each time.
  The device is built once and reused; the idle sleep (no submitted GPU work) is what cools
  the GPU. Use a small cooldown to validate the script, ~120 s for real runs.
- `--repeats` runs each startup value N times; per-step stats are aggregated across repeats
  with a pooled variance (law of total variance for equal-sized groups:
  `mean(std_i²) + var(mean_i)`).
- Every repeat measures the startup values in a **different randomized order** (`--seed`
  controls it, default 0). This decouples the startup-frame effect from position in the run
  sequence — a fixed order would confound "few startup frames" with "measured while the
  machine was coldest overall". The per-repeat order is printed at run time.
- `--target candidate` instead sweeps the candidate `startup_frames` via `run_evaluation`
  (one reference measured up front and reused). Supported, but carries the warming confound
  — prefer `reference`.

Per-step timing is read straight from `ReferencePerformance.steps` (reference) or
`EvaluationResult.performance_history` (candidate); no pipeline internals are tapped.

## Run

```bash
# RUN_DIR is the run root; TRIAL_ID is passed separately.
# Fast validation (tiny cooldown, single repeat):
uv run experiments/StartupFrameSweep/startup_frame_sweep.py \
    output/runs/7fBSWy_sceneProbe_2026-07-08_013603_69b2 trial_0023 \
    --startup-values 0,50 --repeats 1 --cooldown 2

# Full sweep (the real, slow measurement run):
uv run experiments/StartupFrameSweep/startup_frame_sweep.py \
    output/runs/7fBSWy_sceneProbe_2026-07-08_013603_69b2 trial_0023 \
    --startup-values 0,10,50,100,500 --repeats 3 --cooldown 120
```

The `TRIAL_ID` positional is only used to resolve the reference shader / config (and the
candidate in `--target candidate`).

## Outputs (`output/<target>_<timestamp>/`)

| File | Contents |
| --- | --- |
| `first_step_per_run.csv` | per (startup, repeat): first-step min/max/mean/std/var |
| `first_step_summary.csv` | per startup: aggregated min/max/mean, pooled variance/std |
| `trajectory_summary.csv` | per (startup, step): min/max/mean, pooled variance |
| `first_step_vs_startup.png` | mean±(min–max) and variance vs startup (hypothesis 1) |
| `trajectory.png` | per-step mean/band + variance, one panel per startup (hypothesis 2) |
| `trajectory_means_overlay.png` | per-step mean curves, all startups overlaid |
| `raw/*.json` | raw per-run reports for reproducibility |
