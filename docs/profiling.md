# Profiling

The pipeline ships two complementary profiling utilities:

- **`common.GpuProfiler`** — wraps slangpy's debug-group and timestamp-query
  APIs. It is both a low-cost source of named regions for external tools
  (Nsight Graphics, RenderDoc) and the engine behind the evaluation loop's
  per-frame GPU timing.
- **`common.CpuProfiler`** — wall-clock timing of the *CPU* work on the training
  hot path (numpy permutation, command recording, readback/sync, early stopping,
  W&B logging). Use it to explain GPU idle time *between* epochs, which Nsight
  attributes to "waiting on the host".

Both share the same `RegionTiming` tree type and `aggregate_region_means` helper,
and both follow the same ergonomic contract: a single instance is always present
on the hot path (call sites never check for `None`), and when disabled the
`region(...)` context manager is a near-free no-op.


## Configuration

Add a `profiling` block to the pipeline config; all fields have defaults:

```json
{
  "profiling": {
    "timestamps_enabled": false,
    "log_per_step_to_wandb": true,
    "max_regions": 256,
    "cpu_level": "off"
  }
}
```

| Field | Default | Effect |
|-------|---------|--------|
| `timestamps_enabled`     | `false` | Master switch for GPU timestamp queries. With it off, regions still emit debug groups (free) but no GPU timings are recorded or logged. |
| `log_per_step_to_wandb`  | `true`  | When timestamps are on, attach per-region `mean_ms`/`min_ms`/`max_ms` to each epoch's W&B log entry. |
| `max_regions`            | `256`   | Lower bound on GPU query-pool capacity. `mlp_stage` automatically raises it to `batches_per_epoch` when larger. |
| `cpu_level`              | `"off"` | CPU profiling level: `"off"`, `"coarse"`, or `"fine"`. Controls `common.CpuProfiler` (see [CPU profiling](#cpu-profiling)). Independent of the GPU timestamp switches above. |

## Direct API usage

```python
from common.GpuProfiler import GpuProfiler, COLOR_TRAIN, COLOR_EVAL

profiler = GpuProfiler(device, timestamps_enabled=True, max_regions=128)

for batch_idx in range(num_batches):
    cmd = device.create_command_encoder()
    with profiler.region(cmd, "train_step", color=COLOR_TRAIN):
        train_batch_fn.append_to(cmd, ...)
        optimizer_step_fn.append_to(cmd, ...)
    device.submit_command_buffer(cmd.finish())

trees = profiler.collect()  # blocks on device.wait(), reads back timestamps
for root in trees:
    for qualified_name, duration_ms in root.flatten():
        print(f"{qualified_name}: {duration_ms:.3f} ms")
```

Regions work identically on `PassEncoder` instances (render passes, compute
passes) — pass the encoder you want to annotate:

```python
with command_encoder.begin_compute_pass() as pass_encoder:
    with profiler.region(pass_encoder, "reduction_pyramid"):
        kernel.dispatch(pass_encoder, ...)
```

Nested regions:

```python
with profiler.region(cmd, "epoch", color=COLOR_TRAIN):
    with profiler.region(cmd, "forward"):
        train_batch_fn.append_to(cmd, ...)
    with profiler.region(cmd, "optimizer"):
        optimizer_step_fn.append_to(cmd, ...)
```

`collect()` yields one root `RegionTiming("epoch", duration_ms=...)` with two
children. Use `RegionTiming.flatten()` to walk the tree as
`(qualified_name, duration_ms)` pairs.

## How the pipeline uses it

### Renderer

`FragmentRenderer` accepts an optional `profiler` (and `profiler_region_name`,
default `"render"`). When set, every `render()` call is wrapped in a region:

```python
from renderer.Renderer import FragmentRenderer

renderer = FragmentRenderer(device, slang_path, profiler=profiler)
renderer.render(uniforms)        # emits a "render" region into `profiler`
```

The profiler can be swapped at runtime via `renderer.set_profiler(...)` —
the evaluation loop relies on this to attach a temporary timestamps-enabled
profiler around its measurement window only.

### Evaluation (`training_loop/evaluation.py`)

`_measure_renderer_step` allocates a per-step profiler sized to
`measurement_frames`, attaches it to the renderer, issues all N renders, and
calls `profiler.collect()` exactly once. Previously each frame paid a full
pipeline drain; now there is one drain per (trajectory step, side). The
returned per-frame durations are aggregated into `_StepPerf`
(mean/min/max/std) identically to before — only the measurement mechanism
changed.

### Training (`training_loop/training.py`)

`train_model` requires a `profiler` argument (non-optional). The epoch is
wrapped in an outer `epoch_{N}` region, every batch in a nested `train_step`
region, the per-epoch training-loss reduction picks up a `reduction_sum`
region from `ParallelReducer`, and validation gets its own `validation_eval`
region plus another `reduction_sum`:

```python
with profiler.region(cmd, f"epoch_{epoch}", color=COLOR_TRAIN):
    for batch_idx in range(num_batches_per_epoch):
        with profiler.region(cmd, "train_step", color=COLOR_TRAIN):
            train_batch_fn.append_to(cmd, ...)
            optimizer_step_fn.append_to(cmd, ...)
# ... submit ...
# reducer.reduce_buffer_sum(...) emits its own "reduction_sum" region
# _evaluate_dataset_loss(...) emits "validation_eval" + a follow-up reduction
```

At the end of every epoch the loop calls `profiler.collect()` to drain all
regions recorded above and (when `profile_log_per_epoch=True`) appends
`profile/<qualified_name>/{mean,min,max}_ms` entries to the epoch's W&B log.
Qualified names mirror the nesting, e.g.
`profile/epoch_3/train_step/mean_ms`,
`profile/epoch_3/reduction_sum/mean_ms`,
`profile/epoch_3/validation_eval/mean_ms`.

`train_model` also takes a `cpu_profiler` argument (a `common.CpuProfiler`,
defaulting to a disabled instance when omitted) and instruments the CPU side of
the same loop — see [CPU profiling](#cpu-profiling) below.

### ParallelReducer (`common/ParallelReduction.py`)

`ParallelReducer` accepts an optional `profiler` at construction. When
omitted it builds a markers-only profiler internally so the dispatch
sequence still emits debug groups. With one provided (e.g. the trial-level
profiler), the whole reduction pipeline shows up as a single named region
in Nsight and contributes timing rows to `collect()`:

```python
reducer = ParallelReducer(device, profiler=profiler)
total = reducer.reduce_buffer_sum(loss_buffer, count=N)
# Nsight shows: reduction_sum { dispatch, dispatch, ... }
```

The refactor also batches the previously per-dispatch submits into a single
command-buffer submit per reduce call, which makes profiler regions span
coherent work units (and incidentally reduces command-queue churn).

### MLP stage (`pipeline/mlp_stage.py`)

`_mlp_trial_body` always constructs a `GpuProfiler` (markers-only or
timestamps-enabled depending on `pipeline_cfg.profiling.timestamps_enabled`)
and threads it through `train_model`. Slot budget is sized to one full
epoch: `max(profiling.max_regions, 2 * batches_per_epoch + 16)` — enough
for `epoch + train_step×N + reduction + validation_eval + reduction +
headroom`.

- **Off (default)**: markers still emitted; no query pool allocated; no W&B
  timing keys logged.
- **On**: each epoch's W&B log gains `profile/<qualified>/*_ms` keys for
  every recorded region.

It also constructs one `CpuProfiler(level=pipeline_cfg.profiling.cpu_level)` per
trial, threads it through `train_model`, and wraps the `run_evaluation` call in a
coarse `"evaluation"` region.

---

# CPU profiling

`common.CpuProfiler` times CPU-side work with `time.perf_counter()`. It exists to
answer "what is the host doing while the GPU sits idle between epochs?" — the
permutation shuffle, command recording, the loss readback/sync, early-stopping
evaluation, and the W&B logging calls.

## Levels

`CpuProfiler` is gated by a `ProfileLevel` (set from `profiling.cpu_level`). Each
`region(...)` declares the minimum level at which it records; below that level
the context manager is a bare `yield` with no timing or allocation.

| Level      | Records | Per-epoch W&B rows | Dashboard "Duration" tab |
|------------|---------|--------------------|--------------------------|
| `off` (default) | nothing — zero-overhead | none | hidden |
| `coarse`   | the run-level phase split (dataset collection / training / evaluation) | none | top-level breakdown only (same as today) |
| `fine`     | coarse **plus** the per-epoch sub-region breakdown inside `train_model` | one `cpu_profile/*` row per epoch | top-level breakdown + two per-region training breakdowns |

The coarse phase totals come from the existing wall-clock summary fields
(`dataset_stats.collection_duration_s`, `train/total_duration_s`,
`eval/total_duration_s`); coarse mainly *enables the dashboard tab* and adds no
new per-epoch logging. The fine level is where the new `cpu_profile/*` data
comes from.

## Direct API usage

```python
from common.CpuProfiler import CpuProfiler, ProfileLevel

cpu = CpuProfiler(level=ProfileLevel.FINE)   # or "fine"

for epoch in range(n):
    with cpu.region("permutation", level=ProfileLevel.FINE):
        provider.begin_epoch(...)
    with cpu.region("record_cmd", level=ProfileLevel.FINE):
        ...  # build the command buffer
    tree = cpu.collect()          # per-epoch RegionTiming list; resets the roots

print(cpu.totals_s())             # cumulative per-region seconds, e.g.
                                  # {'permutation': 0.42, 'record_cmd': 1.8, ...}
```

`region(...)` nests exactly like `GpuProfiler` and returns the same
`RegionTiming` tree from `collect()`. A disabled instance keeps every call site
working at near-zero cost:

```python
cpu = CpuProfiler()                            # level=OFF
with cpu.region("permutation", level=ProfileLevel.FINE):
    provider.begin_epoch(...)                  # body just runs
assert cpu.collect() == []
```

`totals_s()` is the cumulative wall-clock per region over the profiler's whole
life (across all epochs), used for the trial-level summary; `collect()` only
returns regions recorded since the previous call.

## What `train_model` measures (fine)

Each region wraps exactly one cause on the hot path:

| Region | Wraps |
|--------|-------|
| `permutation` | `batch_provider.begin_epoch(...)` — numpy shuffle + index upload |
| `record_cmd` | recording the epoch's training command buffer |
| `train_dispatch` | submit + training-loss reduction **and its readback** (a GPU drain) |
| `validation` | validation-loss eval + **its readback** (another GPU drain) |
| `early_stopping` | the early-stopping decision |
| `aggregate_region_means` | draining + aggregating the GPU profiler tree |
| `wandb_log` | the main `run.log(epoch_log)` metrics call |
| `profile_log` | the separate `cpu_profile/*` logging call (see below) |

## Log organization

CPU profiling data is logged in a **separate `run.log()` call** so it never mixes
into the training-metrics row:

- **Per-epoch (W&B history, fine only)** — a row keyed by `train/epoch`:
  `cpu_profile/train/<region>/mean_ms` for each region above.
- **Trial summary (`wandb-summary.json`, fine only)** — cumulative
  `cpu_profile/train/<region>/total_s` for each region.

Because the drain happens right after `wandb_log`, the two regions recorded *after*
it (`profile_log`, which measures its own logging call, and `early_stopping`) land
in the **next** epoch's per-epoch row. The cumulative `total_s` summary values are
exact regardless — and those are what the dashboard reads.

The breakdown's **"other"** bucket = `train/total_duration_s` −
Σ`cpu_profile/train/<region>/total_s`. A small "other" means the measured regions
account for the epoch CPU time; a large "other" flags an unmeasured hot spot.

## Dashboard ("Duration" tab)

`tools/run_dashboard.py` reads `profiling.cpu_level` from the saved
run config and gates the run-detail **Duration** tab on it:

- **off** — the tab is hidden.
- **coarse** — the existing top-level `Collection / Training / Evaluation / Other`
  stacked bar.
- **fine** — the top-level bar plus two extra stacked breakdowns of the training
  CPU time: one **summed across all trials** (mirroring the top-level
  aggregation) and one for the **best trial only**. Both surface the "other"
  bucket described above.

### Backend-aware buckets

The top-level bar's "compute" segment is labelled per backend, reading
wall-clock fields that each stage already emits (coarse profiling — no
`CpuProfiler` involved):

| Backend | Compute bucket | Source key |
|---------|----------------|------------|
| `mlp`   | **Training**        | per-trial `train/total_duration_s` |
| `lut`   | **Fill LUT**        | per-trial `lut/fill_duration_s` |
| `pysr`  | **Fit expression**  | run-level `summary.json` → `sweep.fit_duration_s` |

`Collection`, `Evaluation` (`eval/total_duration_s`, emitted for every backend),
and `Other` are shared. PySR does not run an HPO loop, so its `Trial generation`
segment is zero and is omitted.

The **fine** per-region sub-breakdown is MLP-only — its regions (`permutation`,
`record_cmd`, …) come from `train_model`. For LUT/PySR, `cpu_level: "fine"`
renders the same coarse top-level bar as `"coarse"` (no per-region subplot yet).
