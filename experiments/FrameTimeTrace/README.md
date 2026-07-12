# FrameTimeTrace

**Question:** how does a shader's render time behave frame-by-frame across a single
continuous render sequence at a fixed `iTime`?

Given only a `shader_id`, this experiment loads that shadertoy, renders it at one fixed
`iTime` for N frames (default 1000), and stores **every individual per-frame GPU render
time**. It complements `../StartupFrameSweep/`, which showed the same warmup at per-*step*
granularity — here we see it frame-by-frame.

## Hypotheses

1. The first ~10–20 frames are elevated, then frametime generally decreases (GPU clock
   ramp).
2. A residual noise / variance remains in the steady state — it never settles to a constant.

Together these justify the pipeline's design: (1) render several warmup frames, then
(2) average over several measurement frames.

## How it works

- `validate_shader_assets(shader_id)` loads `slangtoys/<shader_id>/` (no run/trial needed),
  then `create_renderer_from_config` builds the renderer for the image pass.
- All uniforms are held **identical every frame** (fixed `iTime`, `iFrame`, `iMouse`) so the
  workload is constant and the only variation is GPU warmup + residual noise.
- A `--cooldown` idle sleep runs before each trace so the GPU starts cold and the ramp is
  visible. The device/renderer are built once; the idle sleep (no GPU work) is what cools
  the GPU.
- One untimed **pre-warm** render forces shader-pipeline / resource creation up front, so
  the one-time compile/upload cost is not baked into frame 0 (use `--no-prewarm` to include
  it).
- Raw per-frame durations come from `training_loop.evaluation._measure_renderer_step` — the
  one helper that returns the individual per-frame `duration_ms` list.
- `--repeats` captures several traces (cooldown before each) so you can average the warmup
  curve and separate reproducible warmup from per-trace residual noise.

## Run

```bash
# Fast validation (small N, tiny cooldown):
uv run experiments/FrameTimeTrace/frame_time_trace.py 7fBSWy \
    --num-frames 200 --repeats 1 --cooldown 2

# Real trace:
uv run experiments/FrameTimeTrace/frame_time_trace.py 7fBSWy \
    --time 0 --num-frames 1000 --cooldown 120 --repeats 3
```

`SHADER_ID` is any subdirectory of `slangtoys/`.

### Measurement options

`--time` (fixed iTime), `-n/--num-frames`, `--repeats`, `--cooldown`, `--width/--height`
(default 1280×720), `--warmup-cutoff` (warmup/steady split for the stats, default 50),
`--chunk-size` (0 = one profiler window), `--no-prewarm`.

### Plotting options (do not affect the measurement)

These only change how the trace figures are drawn:

- `--smooth-window` — rolling-median window in frames for the overlay (default 15).
- `--ignore-first` — frames excluded when auto-computing the clipped y-range, i.e. the
  initial transient (default 10). Raise it if the transient lasts longer than ~10 frames.

## Outputs (`output/<shader_id>_t<time>_<timestamp>/`)

| File | Contents |
| --- | --- |
| `frametimes.csv` | every raw sample: `repeat, frame_index, frametime_ms` |
| `summary.csv` | per repeat (+ pooled) stats for `warmup` / `steady` / `all` scopes: mean, std, variance, min, max, cv |
| `per_index_summary.csv` | (only when `--repeats > 1`) per-frame-index mean/std/min/max across repeats |
| `frametime_clipped.png` | frametime vs index, y clipped to the steady band; rolling-median overlay, steady-mean line, warmup shading, off-scale frames annotated (hypotheses 1 & 2) |
| `frametime_log.png` | same data on a log y-axis (shows the full transient) |
| `steady_state_hist.png` | distribution of steady-state frametimes → residual noise (hypothesis 2) |

The raw data is drawn as a single line for one trace, or a **min–max band across repeats**
when `--repeats > 1`. The smoothed overlay is a **rolling median** (robust to the initial
transient), not an EMA — an EMA seeded on a 36 ms frame is dragged for dozens of frames.
