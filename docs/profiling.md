# GPU Profiling

The pipeline ships a small profiling utility, `common.GpuProfiler`, that wraps
slangpy's debug-group and timestamp-query APIs into a context-manager-based
interface. It is used both as a low-cost source of named regions for external
tools (Nsight Graphics, RenderDoc) and as the engine behind the evaluation
loop's per-frame timing measurements.


## Configuration

Add a `profiling` block to the pipeline config; all fields have defaults:

```json
{
  "profiling": {
    "timestamps_enabled": false,
    "log_per_step_to_wandb": true,
    "max_regions": 256
  }
}
```

| Field | Default | Effect |
|-------|---------|--------|
| `timestamps_enabled`     | `false` | Master switch for timestamp queries. With it off, regions still emit debug groups (free) but no timings are recorded or logged. |
| `log_per_step_to_wandb`  | `true`  | When timestamps are on, attach per-region `mean_ms`/`min_ms`/`max_ms` to each epoch's W&B log entry. |
| `max_regions`            | `256`   | Lower bound on query-pool capacity. `mlp_stage` automatically raises it to `batches_per_epoch` when larger. |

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
