# ResolutionSweep

**Question:** how does evaluation **resolution** affect timing and correctness
measurements, across the reference shader and several surrogate backends (SR, MLP, LUT)?

Re-evaluates the reference plus any number of candidates at a set of resolutions and records
the timing + error statistics at each. Mirrors `tools/evaluate_candidate.py` but sweeps
resolutions and compares multiple candidates + the reference in one process.

## Hypotheses

1. **Lower resolution → more measurement noise** (time *and* error): fewer pixels / shorter
   GPU work make per-frame timing jitter and per-step spread larger in relative terms.
2. **Speedup ratio changes at low resolution**: at small framebuffers the GPU is not fully
   utilized, so both reference and candidate hit a fixed-cost floor and the
   candidate/reference render-time ratio shifts away from its high-res value.

## How it works

- Driven by a **JSON config** (see `example.json`); the candidate list is open-ended.
- All candidates must share the same `shader_id`, so **one reference measurement per
  resolution** is a valid, shared speedup denominator; the same trajectory is evaluated for
  every candidate. The reference (canonical) shader is resolved by `shader_id`, identical
  across runs.
- Device is built **once**. For each resolution: measure the reference once, then run each
  candidate via the pipeline's `run_evaluation` reusing that reference. Per-step timing
  comes from `performance_history` (candidate) / `ReferencePerformance.steps` (reference).
- Setting the render size + clearing `correctness_resolution` evaluates both timing and
  correctness at that resolution; `iResolution` is retargeted so nothing stretches.
- `startup_frames` (default 100) and `measurement_frames` (default 200) are applied to both
  the candidate and reference passes. `repeats>1` runs each resolution multiple times in a
  randomized order with an optional `cooldown`; plots then average over repeats.

### Noise measures

- **Timing** has genuine per-frame jitter. We report two coefficients of variation:
  `time_cov_within` = mean over steps of `std/mean` across the identical measurement frames
  (pure timing noise), and `time_cov_across` = `std/mean` of the per-step means (adds
  scene-content variation across the trajectory).
- **Error is deterministic per step** (same reference/candidate renders → fixed FLIP/MSE),
  so there is no per-frame measurement jitter. `error_std` / `error_cov` therefore capture
  *across-step content sensitivity*, not measurement noise — whether that grows at low
  resolution is what the error-noise panel tests.

## Run

```bash
# Fast validation (2 resolutions, tiny budget):
uv run experiments/ResolutionSweep/resolution_sweep.py experiments/ResolutionSweep/example_fast.json

# Full sweep (8 resolutions, startup=100, measurement=200):
uv run experiments/ResolutionSweep/resolution_sweep.py experiments/ResolutionSweep/example.json
```

## Config schema (`example.json`)

| Key | Default | Meaning |
| --- | --- | --- |
| `candidates` | *(required)* | List of `{label, run_dir, trial_id}`; optional `weights` / `lut` / `inference_shader` overrides (as in `evaluate_candidate.py`). |
| `reference_run` | first candidate's run | Run dir providing the reference shader + base eval config. |
| `trajectory` | `reference_run/trajectory.json` | Trajectory (`{"uniforms": [...]}`) evaluated for all. |
| `metric` | reference_run's metric | `mse_gpu` / `mse_cpu` / `flip_gpu` / `flip_cpu`. |
| `startup_frames` | 100 | Clock-ramp frames before the first step (both passes). |
| `measurement_frames` | 200 | Timed frames per step (both passes). |
| `warmup_per_step` | 0 | Discarded frames per step. |
| `resolutions` | 8-point 16:9 sweep 1440p→72p | List of `{label, width, height}`. |
| `repeats` | 1 | Runs per (candidate, resolution). |
| `cooldown` | 0 | Idle seconds before each run. |
| `seed` | 0 | Shuffle seed used when `repeats>1`. |

## Outputs (`output/<timestamp>/`)

| File | Contents |
| --- | --- |
| `results.csv` | one row per (label, role, resolution[, repeat]) with time + error stats |
| `results.json` | full structured results + the config, for reproducibility |
| `timing.png` | 3 panels: render time vs pixels (log-log, min–max band), speedup vs resolution, timing CoV vs resolution |
| `error.png` | 2 panels: error mean ±std vs resolution, error CoV vs resolution |
| `raw/…` | per-run `eval_report.json` / `reference_eval_report.json` |

`results.csv` columns: `label, backend, role, res_label, width, height, pixels, repeat,
time_mean_ms, time_min_ms, time_max_ms, time_std_across_ms, time_within_std_ms,
time_cov_within, time_cov_across, speedup_ratio, error_mean, error_std, error_min,
error_max, error_cov` (reference rows leave speedup/error blank).
