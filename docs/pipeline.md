# Surrogate Training Pipeline

The pipeline (entry point `main.py`) automates the workflow that was
previously orchestrated by hand in `samples/TrainingLoop/example.py`:

1. Load a pipeline config from JSON.
2. Validate that the requested slangtoy and its media files exist.
3. Create a fresh `output/<shader-id>_<YYYY-MM-DD_HHMMSS>/` run folder.
4. Generate the data-collection and inference shader variants.
5. Collect (or load) a training dataset and persist it locally.
6. Run a surrogate-specific optimisation loop (MLP today; PySR + LUT
   stubbed via the `SurrogateStage` registry).
7. Evaluate every trial against the canonical shader and write a JSON
   report.

Everything that is local (datasets, weights, generated shaders, eval
reports) lives inside the run folder. Only metrics, hyperparameters and
small text artefacts are logged to W&B, so the project's online storage
stays small.

## Usage

```bash
uv run main.py --config configs/example_mlp.json
```

`--config` also accepts a directory, in which case all `*.json` files inside are run sequentially in alphabetical order.
A failed run is logged and skipped; the batch continues with the next config and exits with the worst exit code seen.

Optional flags:

| Flag             | Purpose                                                      |
|------------------|--------------------------------------------------------------|
| `--log-level`    | `silent` / `error` / `warn` / `info` / `debug` / `verbose` / `trace` |
| `--no-wandb`     | Force `wandb.mode = "offline"` regardless of the config      |
| `--dry-run`      | Resolve all target functions and print planned runs, then exit without creating any output |
| `--output-root`  | Override the default `output/` directory                     |

A starter config lives at [`configs/example_mlp.json`](../configs/example_mlp.json).

## Config schema

The config is a single JSON object. Required keys are marked **required**.

### Top level

| Key                  | Type    | Default | Notes                                                        |
|----------------------|---------|---------|--------------------------------------------------------------|
| `shader_id`          | string  | **required** | Resolves to `slangtoys/<shader_id>/shader.json`         |
| `target_function`    | string \| string[] \| absent | `null` | Float-only Slang function(s) to replace with surrogates. A plain string trains one model. A JSON array trains one model per entry. Omitting the key (or setting it to `null`) triggers **auto-discovery**: the pipeline reflects the shader, filters all float-only top-level functions, and starts one run per suitable function. |
| `transitive_globals` | bool    | `false` | Add globals read by transitive callees as MLP inputs         |
| `render`             | object  | `{256, 256}` | See [render](#render)                                    |
| `dataset`            | object  | `null`  | Either `dataset` or `dataset_path` must be set               |
| `dataset_path`       | string  | `null`  | Reuse a previously saved `dataset.npz`                       |
| `optimization`       | object  | **required** | See [optimization](#optimization)                       |
| `evaluation`         | object  | defaults | See [evaluation](#evaluation)                              |

### render

```json
{ "width": 256, "height": 256 }
```

### dataset

| Key                       | Type    | Default     | Notes                                          |
|---------------------------|---------|-------------|------------------------------------------------|
| `train_samples`           | int     | required    | Number of training rows                        |
| `validation_samples`      | int     | required    | Number of validation rows                      |
| `max_collection_renders`  | int     | `10000`     | Frame budget for collection                    |
| `buffer_dtype`            | string  | `"float32"` | `float32` is required by `train_model`         |
| `random_seed`             | int     | `12345`     | Used for sampler + train/val split             |
| `time_interval`           | `[f,f]` | `[0,0]`     | iTime sampling range during collection         |

If `dataset_path` is set, the named `.npz` file is loaded instead of
running collection. The file must contain two arrays named `train` and
`validation`, each shape `(N, fan_in + fan_out)`.

### optimization

| Key              | Type   | Default | Notes                                              |
|------------------|--------|---------|----------------------------------------------------|
| `backend`        | string | `"mlp"` | One of `mlp`, `pysr` (TODO), `lut`                 |
| `wandb`          | object | `{...}` | `project`, `entity`, `tags`, `mode`                |
| `sweep`          | object | `{...}` | Forwarded to `wandb.sweep` — see below             |
| `model_defaults` | object | `{...}` | Defaults used where a sweep parameter is absent (MLP only) |
| `lut_defaults`   | object | `{...}` | Defaults for the LUT backend — see [lut_defaults](#lut_defaults) |
| `objective`      | object | `{...}` | Sweep optimisation objective — see [objective](#objective) |

#### sweep

`parameters` follows the verbatim W&B sweep schema. Any key listed in
`parameters` overrides the matching value from `model_defaults` for that
trial. Anything not listed in `parameters` is filled from
`model_defaults`.

```json
{
  "method": "bayes",
  "parameters": {
    "hidden_width": { "values": [16, 32, 64] },
    "learning_rate": { "max": 0.01, "min": 0.0001 },
    "loss": { "values": ["L2", "L2Relative", "L1"] }
  },
  "count": 15
}
```

The W&B sweep metric is **derived automatically** from `optimization.objective`
(see below) — the `metric` key inside `sweep` is ignored at runtime.

Optional: set `"sweep_id": "<id>"` to attach to a sweep created
elsewhere instead of creating a new one. `early_terminate` is forwarded
verbatim if present.

**Fixed-parameter runs**: if `parameters` is omitted or set to `{}`, the
pipeline skips W&B sweeps entirely and runs `count` independent trials
(default `count: 1`) using the `model_defaults` hyperparameters. All
trials are grouped together in the W&B UI under the run-folder name, making
it easy to average results across seeds. The output folder structure is
identical to a normal sweep run; `sweep/sweep_id.txt` is not written.

#### model_defaults

| Key                         | Type    | Default          | Notes                                                  |
|-----------------------------|---------|------------------|--------------------------------------------------------|
| `dtype`                     | string  | `"float16"`      | `train_model` currently only supports `float16`        |
| `hidden_layers`             | int     | `1`              |                                                        |
| `hidden_width`              | int     | `32`             |                                                        |
| `hidden_act` / `output_act` | string  | `leaky_relu` / `none` | `none`, `linear`, `relu`, `leaky_relu`, `sigmoid`, `tanh` |
| `frequency_encoding_freqs`  | int     | `0`              | `0` disables the encoding                              |
| `learning_rate`             | float   | `5e-4`           |                                                        |
| `grad_scale`                | float   | `128.0`          |                                                        |
| `batch_size`                | int     | `4096`           |                                                        |
| `max_iterations`            | int     | `3_000_000`      |                                                        |
| `early_stopping`            | object  | `{18, 1e-7}`     | `patience`, `min_delta`                                |
| `loss`                      | string  | `"L2Relative"`   | Slang loss name — becomes `rtxns::mlp::<loss><float, fan_out>`. Valid values: `L1`, `L1Relative`, `MAPE`, `SMAPE`, `L2`, `L2Relative`. Can be included in `sweep.parameters` to search over losses. |
| `shuffle_training_samples`  | bool    | `true`           | Shuffle sample order each epoch; set to `false` for deterministic passes |

#### lut_defaults

Used when `backend` is `"lut"`.  Like `model_defaults`, any key can also
appear in `sweep.parameters` to search over it (e.g. sweep over
`resolution`).

| Key                 | Type              | Default       | Notes                                                                 |
|---------------------|-------------------|---------------|-----------------------------------------------------------------------|
| `resolution`        | int \| int[]      | `16`          | Grid resolution per dimension. A single int is broadcast to all dims. A list must have one entry per input dimension. |
| `sampling`          | string            | `"linear"`    | Lookup mode at inference time. `"linear"` selects `LerpBufferLUT` (multilinear interpolation, 2^IN buffer reads, clamp-to-edge). `"nn"` selects `BufferLUT` (single nearest-cell read). |
| `filling_strategy`  | string            | `"grid"`      | How to populate the LUT cells. Currently only `"grid"` is supported — it dispatches the auto-generated fill shader on the GPU in batches, one thread per cell. `"nn_dataset"` is reserved but temporarily unavailable; setting it fails the trial with a clean error. |
| `domain`            | `[[lo,hi],…]`     | `null`        | Optional per-dimension domain override. When absent the domain is computed as the per-dimension min/max of the training data. A list of `[lo, hi]` pairs, one per input dimension. |
| `max_size_bytes`    | int               | `2147483648`  | Hard upper bound (in bytes) on `n_cells * output_dim * 4`. A trial whose LUT would exceed this is failed **before** any GPU allocation and the offending size is logged. Default is 2 GiB; raise it if you know what you're doing. |
| `fill_batch_size`   | int               | `1048576`     | Number of cells dispatched per fill command. The shader runs `thread_id + offset` indexing so multiple batches are recorded into a single command encoder. Lower this if very high-dimensional LUTs cause GPU TDR / timeouts. |

**Example — sweep over resolution:**

```json
"optimization": {
  "backend": "lut",
  "sweep": {
    "method": "grid",
    "parameters": {
      "resolution": { "values": [8, 16, 32, 64] }
    },
    "count": 4
  },
  "lut_defaults": {
    "sampling": "linear",
    "filling_strategy": "grid"
  }
}
```

**Output artefacts** (per trial, inside `sweep/trials/<trial_id>/`):

| File                              | Contents                                               |
|-----------------------------------|--------------------------------------------------------|
| `hparams.json`                    | Resolved `resolution`, `resolutions`, `sampling`, `filling_strategy`, `domain`, `size_bytes`, `max_size_bytes`, `fill_batch_size` |
| `lut.npz`                         | `FillableBufferLUT` payload: cell data + geometry (`resolutions`, `output_dim`, `dtype`) + the per-dim `Mapping` (`scale`, `offset`, `clamp_enabled`) used to convert world coords to `[0,1]^IN`. Loaded by `FillableBufferLUT.load(device, path)`. |
| `reference.png` / `inference.png` | Still-frame renders (if enabled in `evaluation`)       |
| `eval_report.json`                | Full evaluation metrics                                |

**LUT-specific W&B summary keys** (in addition to the usual `eval/…` and `perf/…` keys): `lut/n_cells`, `lut/size_bytes`, `lut/size_mib`, `lut/sampling`, `lut/resolutions`, `lut/dtype`, `lut/fill_duration_s`, `lut/npz_path`. The size keys are logged **before** the buffer is allocated, so failed-due-to-`max_size_bytes` trials still record what was attempted.

#### objective

Controls what the W&B Bayesian sweep optimises. The pipeline auto-derives
the sweep metric from `name` — no need to set `sweep.metric` manually.

| Key    | Type   | Default        | Notes |
|--------|--------|----------------|-------|
| `name` | string | `"neg_mean"`   | Objective identifier (see table below) |
| `k`    | float  | `50.0`         | Scale factor used only by `log_speedup_scaled` |

All log-based formulas use **log₁₀**. Everything is **maximised**.

| `name`                       | Formula                                    | W&B metric logged |
|------------------------------|--------------------------------------------|-------------------|
| `neg_mean`                   | -MSE (default)                             | `eval/objective/neg_mean` |
| `speedup_only`               | speedup                                    | `eval/objective/speedup_only` |
| `speedup_over_error`         | speedup / mse                              | `eval/objective/speedup_over_error` |
| `speedup_log_error`          | speedup · (−log₁₀ mse)                    | `eval/objective/speedup_log_error` |
| `log_speedup_scaled`         | log₁₀(speedup) / (1 + k · mse)            | `eval/objective/log_speedup_scaled` |
| `log_speedup_psnr`           | log₁₀(speedup) · PSNR                     | `eval/objective/log_speedup_psnr` |
| `clamped_speedup_log_error`  | max(speedup − 1, 0) · (−log₁₀ mse)        | `eval/objective/clamped_speedup_log_error` |
| `speedup_minus1_log_error`   | (speedup − 1) · (−log₁₀ mse)              | `eval/objective/speedup_minus1_log_error` |

The following metrics are always logged to W&B regardless of objective:
`eval/mse_mean`, `eval/mse_std`, `eval/mse_min`, `eval/mse_max`,
`eval/psnr`, `eval/log_mse`, `eval/speedup_ratio`.

**Example — optimise for speed/quality trade-off:**

```json
"optimization": {
  "backend": "mlp",
  "objective": {
    "name": "log_speedup_scaled",
    "k": 30.0
  },
  "sweep": { ... }
}
```

### evaluation

| Key                     | Type    | Default     | Notes                              |
|-------------------------|---------|-------------|------------------------------------|
| `num_frames`            | int     | `100`       | Frames sampled during evaluation   |
| `time_interval`         | `[f,f]` | `[0,0]`     | iTime range for evaluation         |
| `metric`                | string  | `"mse_gpu"` | `mse_gpu` or `mse_cpu`             |
| `save_reference_image`  | bool    | `true`      | Save `reference.png` per trial     |
| `save_inference_image`  | bool    | `true`      | Save `inference.png` per trial     |
| `random_seed`           | int     | `23`        |                                    |
| `warmup_frames`         | int     | `50`        | Frames rendered (both renderers) before timing starts, to stabilise GPU clock |

## Output layout

When **more than one run** is dispatched (list or auto `target_function`, or
a directory of configs), the pipeline creates an additional **suite folder**
alongside the individual run folders:

```
output/suite_<YYYY-MM-DD_HHMMSS>/
├── suite.log              # plain-text record of every run start/outcome
├── suite_summary.json     # structured JSON: planned runs, outcomes, and
│                          #   (auto/list mode) full per-function analysis
└── configs/               # verbatim copies of all input configs
```

`suite_summary.json` includes a `function_analyses` section for list and
auto modes. Each function entry records whether it was suitable for a
surrogate, the rejection reason if not, and the `run_id` / status of the
run that was created for it.

```
output/<shader-id>_<YYYY-MM-DD_HHMMSS>/
├── run.log                     # full Logger output (file mirror of console)
├── config.json                 # verbatim copy of the input config
├── resolved_config.json        # config after defaults are applied (+ evaluation.trajectory_samples)
├── trajectory.json             # fully resolved evaluation trajectory samples
├── shaders/
│   ├── <id>_collect.slang                    # data-collection variant (used by stage 5)
│   ├── <id>_infer.slang                      # MLP base inference template
│   ├── <id>_infer_<trial_id>.slang           # MLP per-trial shader (defines inlined)
│   ├── <id>_lut_fill.slang                                  # LUT GPU-fill shader (one per run; uses FillableBufferLUT + Mapping; lut backend only)
│   └── <id>_lut_infer_<sampling>_<trial_id>.slang           # LUT per-trial inference shader (concrete BufferLUT or LerpBufferLUT baked in)
├── dataset/
│   ├── dataset.npz             # train + validation as float arrays
│   └── stats.json              # per-column min/mean/max + collection stats
├── sweep/
│   ├── sweep_id.txt            # to re-attach with --sweep_id later
│   └── trials/
│       └── trial_<wandb_run_id>/
│           ├── hparams.json
│           ├── weights.json                    # MLP: serialised weights
│           ├── model_initializer_autogen.h     # MLP: defines for this trial (debugging)
│           ├── lut.npz                         # LUT: data + geometry + Mapping (load with FillableBufferLUT.load)
│           ├── reference.png   # if eval.save_reference_image
│           ├── inference.png   # if eval.save_inference_image
│           ├── eval_report.json
│           └── error.txt       # only if the trial failed
└── summary.json                # per-trial outcomes + best result
```

Each trial folder is named after its W&B run id, so `ls
sweep/trials/` lines up 1:1 with the run list in the W&B UI.

## Replay Trial Videos

Render a persisted trial along the evaluation trajectory. By default the
replay resolution uses `evaluation.correctness_resolution` from the run's
`resolved_config.json`; override either dimension with CLI flags if you want a
different video size.

```bash
uv run visualization/render_video.py output/<run-id>
```

Optional flags:

```bash
uv run visualization/render_video.py output/<run-id> --trial-id <trial-id> --fps 15 --width 1024 --height 1024
```

Video output defaults to `<run>/generated/video.mp4` (H.264 via `libx264`).
The replay renders a 3-panel comparison in this order: reference, inference,
and an error heatmap. The error panel currently supports squared and absolute
error, and its transform is implemented as a small pluggable pipeline so flip
or other modes can be added later.

The replay loads the canonical shader config from `slangtoys/<shader-id>/shader.json`,
so canonical rendering is available for future side-by-side and error-video tooling.

## Adding a new surrogate backend

1. Create `src/pipeline/<name>_stage.py` exporting a class that
   implements the `SurrogateStage` Protocol from
   [`src/pipeline/surrogate.py`](../src/pipeline/surrogate.py):

   ```python
   class MyBackend:
       name = "my-backend"

       def optimize(self, ctx: SurrogateContext) -> SurrogateResult: ...
   ```

2. Register it inside `surrogate._bootstrap()`:

   ```python
   from .my_stage import MyBackend
   register_backend("my-backend", MyBackend)
   ```

3. Use the shared `evaluation_stage.run_evaluation(...)` helper to
   evaluate each candidate. It handles renderer construction, metric
   resolution, image dumps and the eval report. Backends only supply
   the `attach_inference(renderer)` callback.

The `SurrogateContext` already exposes the dataset payload, the device,
the run paths, the shader config and the inference shader path — most
backends should not need anything else from the orchestrator.

### Adding A New Backend To Video Replay

Video replay uses a separate loader registry in `src/visualization/surrogates.py`.
To support a new backend:

1. Implement `LoadedSurrogate.attach(renderer)` for the backend artifact.
2. Add a loader function that reads trial files and returns that object.
3. Register it with:

```python
register_surrogate_loader("my-backend", _load_my_backend)
```

No CLI changes are required once the loader is registered.

The frame compositor itself lives in `src/renderer/VideoRenderer.py` so future
replay modes can reuse the same rendering and encoding utilities outside the
CLI.

## Reproducibility

- `config.json` and `resolved_config.json` are written before the
  pipeline does any GPU work.
- The dataset is dumped to `dataset.npz` regardless of whether it was
  freshly collected or loaded; downstream re-runs can reuse it via
  `dataset_path`.
- Every trial captures its hyperparameters, weights, generated header
  and eval report.
- `summary.json` lists every trial with its status, error metric and
  trial directory, so failed trials remain visible.

## Error handling

- Pre-flight failures (missing files, invalid config, target function
  not found, target not float-only) abort with exit code 2 *before* any
  output is written.
- Trial-level failures (compile errors, OOM, training failures) are
  caught at the trial boundary, logged with category
  `LogCategory.COMPILATION`, marked in the W&B run summary and recorded
  in `summary.json` — the sweep continues to the next sample.
- `Ctrl-C` aborts cleanly with exit code 130 and still writes
  `summary.json`.
