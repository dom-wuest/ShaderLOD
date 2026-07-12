# PerStepFrameTrace

**Question:** after a one-time GPU startup ramp, do the *first frame(s) of each trajectory
step* also run hot — i.e. does the evaluation pipeline need `warmup_per_step > 0`, or is a
single `startup_frames` ramp enough? And how many `measurement_frames` per step are needed
for a stable per-step mean?

Given only a `shader_id`, it builds a `LinearTimeGenerator` trajectory, renders
`startup_frames` discarded frames **once**, then for **every** step records all
`measurement_frames` individual per-frame GPU render times with **no per-step warmup
discarded** (`warmup_per_step` is fixed at 0 by design, so the transient is observed instead
of thrown away). `--repeats N` re-runs the whole trajectory N times and averages each
(step, frame) cell to cut GPU noise. Because `iTime` changes per step, the plots detrend each
step by its own steady baseline to separate the within-step transient from workload.

```bash
uv run experiments/PerStepFrameTrace/per_step_frame_trace.py 7fBSWy \
    --steps 100 --measurement-frames 200 --startup-frames 100 --repeats 3 --cooldown 120
```

## Parameters

| Flag | Default | Meaning |
| --- | --- | --- |
| `shader_id` | — | subdirectory of `slangtoys/` (positional) |
| `--steps` | 100 | trajectory steps (`num_samples`) |
| `--t-min` / `--t-max` | 0 / 10 | trajectory `iTime` range |
| `-m` / `--measurement-frames` | 200 | timed frames recorded per step |
| `--repeats` | 1 | run the whole trajectory N times, average per cell |
| `--startup-frames` | 100 | discarded warmup frames, once before the first step |
| `--width` / `--height` | 1280 / 720 | render resolution |
| `--iframe` | 32 | fixed `iFrame` uniform |
| `--cooldown` | 120 | GPU idle sleep before each repeat (s) |
| `--no-prewarm` | off | include the one-time compile/upload cost in frame 0 |
| `--steady-cutoff` | 50 | frames dropped when computing each step's steady baseline |
| `--warmup-probe` | 5 | first frames for the `first_over_steady` ratio |
| `--smooth-window` | 15 | rolling-median window for the concatenated plot |
| `--tol` | 0.01 | convergence tolerance (fraction) for the convergence plot |
| `--output` | auto | output dir (default `output/<shader_id>_<timestamp>/`) |

## Outputs

| File | Contents |
| --- | --- |
| `frametimes.csv` | raw samples: `repeat, step_index, iTime, frame_index, frametime_ms` |
| `per_step_summary.csv` | per step: `mean/std/min/max_ms`, `steady_mean_ms`, `first_over_steady` |
| `within_step_index_summary.csv` | per within-step frame index: mean/std/min/max of the detrended value across steps |
| `concatenated_series.png` | P1 — all frames end-to-end with step boundaries; a sawtooth ⇒ per-step re-warm |
| `detrended_heatmap.png` | P2 — step × frame grid, color = frametime − step steady median |
| `avg_transient_curve.png` | P3 — detrended per-frame mean±(10–90 pct) averaged over steps |
| `convergence.png` | P4 — running mean vs #frames with ±`--tol` band; annotated frame = min measurement budget |
