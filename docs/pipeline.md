# Surrogate Training Pipeline

The pipeline (entry point `main.py`) automates the workflow that was
previously orchestrated by hand in `samples/TrainingLoop/example.py`:

1. Load a pipeline config from JSON.
2. Validate that the requested slangtoy and its media files exist.
3. Create a fresh `output/runs/<id>_<target>_<YYYY-MM-DD_HHMMSS>_<hex4>/` run folder.
4. Generate the data-collection and inference shader variants.
5. Collect (or load) a training dataset and persist it locally.
6. Run a model backend (MLP, LUT, or PySR). MLP/LUT are driven by the
   configured hyperparameter optimiser (W&B sweeps or Ax); PySR fits once and
   enumerates its Pareto front of expressions as trials (see [model.pysr](#modelpysr)).
7. Evaluate every trial against the canonical shader and write a JSON report.

Everything that is local (datasets, weights, generated shaders, eval
reports) lives inside the run folder. Only metrics, hyperparameters and
small text artefacts are logged to W&B, so the project's online storage
stays small.

## Usage

```bash
uv run main.py --config configs/example_mlp.json
```

`--config` also accepts a directory, in which case all `*.json` files inside
are run sequentially in alphabetical order. A failed run is logged and
skipped; the batch continues with the next config and exits with the worst
exit code seen.

Optional flags:

| Flag             | Purpose                                                      |
|------------------|--------------------------------------------------------------|
| `--log-level`    | `silent` / `error` / `warn` / `info` / `debug` / `verbose` / `trace` |
| `--no-wandb`     | Force `wandb.mode = "offline"` regardless of the config      |
| `--dry-run`      | Resolve all target functions and print planned runs, then exit without creating any output |
| `--output-root`  | Override the default `output/` directory                     |

Starter configs:

- [`configs/examples/wandb_bayes_single.json`](../configs/examples/wandb_bayes_single.json) — W&B Bayesian sweep, single objective.
- [`configs/examples/ax_bayes_single_constrained.json`](../configs/examples/ax_bayes_single_constrained.json) — Ax + outcome constraint `speedup >= 1.0`.
- [`configs/examples/ax_bayes_multi_constrained.json`](../configs/examples/ax_bayes_multi_constrained.json) — Ax multi-objective (minimise error, maximise speedup) + constraint.
- [`configs/examples/ax_random_categorical.json`](../configs/examples/ax_random_categorical.json) — Ax Sobol/random with a categorical parameter.

Each of these inherits its body from `configs/examples/examples.experiment.json`
and only sets the `hpo` block.

## Config schema

A pipeline config is a single JSON object that combines six top-level sections:

```jsonc
{
  "shader_id":        "...",       // required
  "target_function":  "f" | ["f1","f2"] | null,
  "render":           { "width": 256, "height": 256 },
  "dataset":          { ... },     // OR set "dataset_path" instead
  "dataset_path":     "...",
  "model":            { ... },     // surrogate-model choice + per-backend defaults
  "hpo":              { ... },     // optimizer-agnostic hyperparameter search
  "logging":          { ... },     // W&B logging settings (logger only)
  "evaluation":       { ... },
  "sync":             { ... },     // B2 upload (optional)
  "checkpoint":       { ... }      // intermediate MLP weight dumps (optional)
}
```

### Top level

| Key                  | Type    | Default | Notes                                                        |
|----------------------|---------|---------|--------------------------------------------------------------|
| `shader_id`          | string  | **required** | Resolves to `slangtoys/<shader_id>/shader.json`         |
| `target_function`    | string \| string[] \| absent | `null` | Float-only Slang function(s) to replace with surrogates. A plain string trains one model. A JSON array trains one model per entry. Omitting the key (or `null`) triggers **auto-discovery**: the pipeline reflects the shader, filters all float-only top-level functions, and starts one run per suitable function. |
| `transitive_globals` | bool    | `false` | Add globals read by transitive callees as MLP inputs         |
| `render`             | object  | `{256, 256}` | See [render](#render)                                    |
| `dataset`            | object  | `null`  | Either `dataset` or `dataset_path` must be set               |
| `dataset_path`       | string  | `null`  | Reuse a previously saved `dataset.npz`                       |
| `model`              | object  | `{ "type": "mlp" }` | See [model](#model) |
| `hpo`                | object  | **required** | See [hpo](#hpo) |
| `logging`            | object  | `{ "wandb": {...} }` | See [logging](#logging) |
| `evaluation`         | object  | defaults | See [evaluation](#evaluation) |
| `sync`               | object  | `{ "enabled": true, "upload_dataset": false }` | B2 upload toggle |
| `checkpoint`         | object  | `{ "enabled": false }` | Opt-in intermediate MLP weight dumps — see [checkpoint](#checkpoint) |

### render

```json
{ "width": 256, "height": 256 }
```

This resolution drives **dataset collection** and is the **default evaluation
resolution** (timing + correctness). When `evaluation.correctness_resolution` is
set it overrides the evaluation resolution; dataset collection always uses
`render`.

### dataset

| Key                       | Type    | Default     | Notes                                          |
|---------------------------|---------|-------------|------------------------------------------------|
| `train_samples`           | int     | required    | Number of training rows                        |
| `validation_samples`      | int     | required    | Number of validation rows                      |
| `max_collection_renders`  | int     | `10000`     | Frame budget for collection                    |
| `buffer_dtype`            | string  | `"float32"` | `float32` is required by `train_model`         |
| `random_seed`             | int     | `12345`     | Used for sampler + train/val split + acceptance RNG |
| `time_interval`           | `[f,f]` | `[0,0]`     | iTime sampling range during collection         |
| `acceptance_probability`  | float   | `1.0`       | Per-sample accept probability in the collection shader. Must be in `(0, 1]`. |

If `dataset_path` is set, the named `.npz` file is loaded instead of running
collection.

**Acceptance probability.** Each candidate sample produced during collection is
appended to the buffer only with probability `acceptance_probability` (default
`1.0` = accept everything). Lowering it to `p` means a fixed-size buffer needs
roughly `1/p`× more rendered frames to fill — useful for isolating whether lower
evaluation error comes from a larger *dataset* or simply from rendering more
*frames* (broader coverage of the input/time space). The accept/reject decision
uses a per-sample RNG seeded from the target function's input values, the frame
index, and `random_seed`, so runs are reproducible.

The render budget is **not** auto-scaled: when you lower `acceptance_probability`
you must raise `max_collection_renders` accordingly (≈`1/p`×), otherwise
collection aborts once the frame budget is exhausted before the buffer fills.

### model

Selects the surrogate-model backend and provides its per-trial defaults.
Sweep-proposed parameters from `hpo.parameters` override the matching
defaults during each trial.

| Key  | Type   | Default | Notes |
|------|--------|---------|-------|
| `type` | string | `"mlp"` | One of `mlp`, `lut`, `pysr` |
| `mlp`  | object | `{...}` | MLP defaults — see below |
| `lut`  | object | `{...}` | LUT defaults — see below |
| `pysr` | object | `{...}` | PySR defaults — see below |

#### model.mlp

| Key                         | Type    | Default               | Notes |
|-----------------------------|---------|-----------------------|-------|
| `dtype`                     | string  | `"float16"`           | Currently only `float16` is fully supported by `train_model` |
| `hidden_layers`             | int     | `1`                   | |
| `hidden_width`              | int     | `32`                  | |
| `hidden_act` / `output_act` | string  | `leaky_relu` / `none` | One of `none`, `linear`, `exponential`, `shifted_exponential`, `relu`, `leaky_relu`, `sigmoid`, `swish`, `tanh` (see [activations](#activations)). Validated at config load. |
| `frequency_encoding_freqs`  | int     | `0`                   | `0` disables the encoding |
| `learning_rate`             | float   | `5e-4`                | |
| `grad_scale`                | float   | `128.0`               | |
| `batch_size`                | int     | `4096`                | |
| `max_iterations`            | int     | `3_000_000`           | |
| `early_stopping`            | object  | `{true, 18, 1e-7}`    | `enabled` (default `true`), `patience`, `min_delta`. Set `enabled: false` to disable early stopping and train to `max_iterations` |
| `loss`                      | string  | `"L2Relative"`        | Slang loss name. Valid: `L1`, `L1Relative`, `MAPE`, `SMAPE`, `L2`, `L2Relative` |
| `shuffle_training_samples`  | bool    | `true`                | Shuffle sample order each epoch |

##### Activations

`hidden_act` (applied to every intermediate layer output) and `output_act`
(applied to the final output) accept any of the following names. Each maps to
the matching `rtxns::mlp::*Act` activation in `src/rtxns/NeuralModules.py`.
Unknown names are rejected at config load.

| Name                  | rtxns activation        | Notes |
|-----------------------|-------------------------|-------|
| `none`                | `NoneAct`               | Identity — no activation. |
| `linear`              | `LinearAct`             | Identity scaled by a constant (defaults to `1`). |
| `exponential`         | `ExponentialAct`        | `exp(x)`. |
| `shifted_exponential` | `ShiftedExponentialAct` | `exp(x) − 1`-style shifted exponential. |
| `relu`                | `ReLUAct`               | `max(0, x)`. |
| `leaky_relu`          | `LeakyReLUAct`          | Leaky ReLU (negative slope defaults to `0.01`). |
| `sigmoid`             | `SigmoidAct`            | Logistic sigmoid, output in `(0, 1)`. |
| `swish`               | `SwishAct`              | `x · sigmoid(x)`. |
| `tanh`                | `TanhAct`               | Hyperbolic tangent, output in `(−1, 1)`. |

A common pattern is a non-linear `hidden_act` (e.g. `leaky_relu`) with
`output_act: "none"` for unbounded regression, or `sigmoid` / `tanh` when the
target is bounded.

#### model.lut

| Key                 | Type              | Default       | Notes |
|---------------------|-------------------|---------------|-------|
| `resolution`        | int \| int[]      | `16`          | Grid resolution per dim. Int → broadcast to all dims; list → one per input dim. |
| `sampling`          | string            | `"linear"`    | `"linear"` selects `LerpBufferLUT` (multilinear); `"nn"` selects `BufferLUT` (nearest). |
| `filling_strategy`  | string            | `"grid"`      | Currently only `"grid"` is supported. |
| `domain`            | `[[lo,hi],…]`     | `null`        | Optional per-dimension domain override. |
| `max_size_bytes`    | int               | `2147483648`  | Hard upper bound; bigger trials fail before allocation. |
| `fill_batch_size`   | int               | `1048576`     | Cells per fill dispatch. |

#### model.pysr

PySR ([symbolic regression](https://github.com/MilesCranmer/PySR)) is structurally
different from MLP/LUT: a **single `pysr.fit`** on the dataset produces a whole
Pareto front of expressions trading data-fit accuracy against complexity. The
stage evaluates **each Pareto-optimal expression as its own trial** — transpiling
it to Slang, rendering it in place of the target function, and recording
`(error, speedup)`. So one PySR run yields the same multi-trial, Pareto-frontier
output as an MLP MOBO sweep, and **`hpo.parameters` / `hpo.trials` are ignored**
(the candidate count is the front size). The stage always emits a Pareto frontier
(`summary.json` → `sweep.pareto`, plus `sweep/pareto_frontier.json`) regardless of
`hpo.objective.mode`; a `single` objective additionally selects a `best` trial.

Defaults mirror PySR's own, except for a GPU-sensible operator vocabulary. Field
defaults pass straight through to `PySRRegressor`.

| Key                       | Type            | Default | Notes |
|---------------------------|-----------------|---------|-------|
| `niterations`             | int             | `100`   | Genetic-search generations. More = longer/better search. |
| `populations`             | int             | `31`    | Number of evolving populations. |
| `population_size`         | int             | `27`    | Expressions per population. |
| `ncycles_per_iteration`   | int             | `380`   | Mutations per population per iteration. |
| `maxsize`                 | int             | `30`    | Max expression complexity (node count) — bounds the slow end of the front. |
| `maxdepth`                | int \| null     | `null`  | Optional max tree depth. |
| `parsimony`               | float           | `0.0`   | Global pressure toward simpler expressions. |
| `model_selection`         | string          | `"best"`| PySR's own knee pick. Only used for `best` strategy / when reported. |
| `binary_operators`        | (string \| {op, cost})[] | `["+","-","*","/","min","max","pow","mod"]` | Allowed binary ops (must map to Slang). Entries may carry a cost — see [per-operator cost](#per-operator-cost). |
| `unary_operators`         | (string \| {op, cost})[] | `["sin","cos","exp","sqrt","tanh","abs","log","acos","tan","frac"]` | Allowed unary ops. `/`, `exp`, `sqrt`, `log`, `pow`, `acos` can yield Inf/NaN → high render error, not a crash. |
| `fit_subsample`           | int \| null     | `10000` | Randomly subsample the training set before fitting (SR doesn't need millions of points). `null` = use all. |
| `multi_output_strategy`   | string          | `"rank_align"` | For `fan_out > 1`: `rank_align` (pair the k-th member of each output's front), `best` (each output's selected best → one candidate), `exhaustive` (reserved). |
| `max_candidates`          | int \| null     | `null`  | Cap the number of evaluated front candidates. |
| `random_state`            | int \| null     | `null`  | RNG seed. Reproducible runs need this + `deterministic` + `parallelism: "serial"`. |
| `parallelism`             | string \| null  | `null`  | `"multithreading"` (PySR default), `"multiprocessing"`, or `"serial"`. `serial` is required for `deterministic`. |
| `deterministic`           | bool            | `false` | Identical results across runs (requires `parallelism: "serial"` + `random_state`). |
| `extra_options`           | object          | `{}`    | Passthrough merged verbatim into the `PySRRegressor` constructor (e.g. `warm_start`, `batching`). |

**Supported operators.** Any operator listed here must be translatable to a Slang
expression (see `src/shader_parsing/pysr_transpile.py`); an untranslatable
operator makes that candidate a per-trial failure rather than aborting the run.
Notes on the non-obvious ones:

- `pow` is PySR's `^`; `pow(a, b)` is undefined for a negative base with a
  non-integer exponent (→ NaN), same caveat as `sqrt`/`log`.
- `mod` uses **floored** modulo matching SymPy/Julia (`a - b·floor(a/b)`), not
  Slang's truncated `fmod`, so the rendered expression matches what PySR fit.
- `min`/`max` emit nested Slang `min`/`max`; PySR's default `Piecewise` export is
  redirected to `Min`/`Max` internally so it round-trips.
- `acos` is undefined outside `[-1, 1]` (→ NaN, high render error, not a crash).
- `frac` is not a native Julia operator: it is auto-defined as `frac(x) = x -
  floor(x)` (Slang's `frac` intrinsic) and registered with the SymPy exporter, so
  listing `"frac"` in `unary_operators` is all that's required.

##### Per-operator cost

PySR measures an expression's *complexity* as a node count — every operator
costs 1. On a GPU that is wrong: `sin`, `exp`, `pow` and `acos` are far more
expensive than `+` or `*`, so an accuracy-vs-node-count front is not ordered by
anything close to render cost. Give the expensive operators a higher cost and
the front becomes accuracy-vs-*estimated GPU cost* instead.

Any entry of `binary_operators` / `unary_operators` may therefore be written as
an object instead of a bare name:

```jsonc
"pysr": {
  "binary_operators": ["+", "-", "*", { "op": "pow", "cost": 5 }],
  "unary_operators":  ["abs", { "op": "sin", "cost": 3 }, { "op": "exp", "cost": 4 }]
}
```

| Key    | Type   | Default | Notes |
|--------|--------|---------|-------|
| `op`   | string | required | Operator name — same vocabulary as the bare-string form. |
| `cost` | int    | `1`      | Complexity charged per occurrence. Must be an integer `>= 1`. |

- The costs are collected into PySR's `complexity_of_operators`; operators
  without an explicit `cost` are left at PySR's default of 1.
- **`maxsize` becomes a cost budget, not a node count.** With `sin` at cost 4, a
  `maxsize` of 30 buys far fewer `sin`s than before — raise `maxsize` when you
  raise costs, or the expensive end of the front simply disappears.
- An operator listed in both lists (e.g. a name used as unary *and* binary) must
  carry the same cost in both — PySR keys complexity by operator name alone.
- Costs are validated at config load: unknown keys, non-integer or `< 1` costs,
  and duplicated operators are rejected before any GPU work starts.
- Costs are also visible in the run: the fit's W&B run config logs
  `operator_costs`, and `resolved_config.json` writes the annotated form back out
  (so it re-parses into the same config).

*Migration:* the old separate `model.pysr.complexity_of_operators` object has
been removed; a config still using it fails at load with a pointer to this form.

First-run note: PySR boots a Julia backend the first time it runs on a machine
(a one-time multi-minute precompilation); subsequent runs start in seconds.

### hpo

Optimizer-agnostic hyperparameter-optimisation block. Switch between W&B
sweeps and Ax adaptive experimentation by flipping `optimizer`.

| Key            | Type    | Default   | Notes |
|----------------|---------|-----------|-------|
| `optimizer`    | string  | `"wandb"` | `"wandb"` or `"ax"` |
| `strategy`     | string  | `"bayes"` | `"bayes"`, `"random"`, `"grid"` (`"grid"` is W&B-only) |
| `trials`       | int     | `1`       | Total trial count |
| `parameters`   | list    | `[]`      | Typed parameter specs — see [hpo.parameters](#hpoparameters) |
| `objective`    | object  | single neg_error | See [hpo.objective](#hpoobjective) |
| `constraints`  | object  | `{}`      | Outcome constraints (Ax-only) — see [hpo.constraints](#hpoconstraints) |
| `ax`           | object  | `{}`      | Ax-specific knobs (e.g. `parallelism`). Ignored by W&B. |
| `wandb`        | object  | `{}`      | W&B-specific knobs: `sweep_id`, `early_terminate`. Ignored by Ax. |

**Cross-section validation** runs at config-load time:

- `objective.mode == "multi"` requires `optimizer == "ax"`.
- Any non-empty `constraints` requires `optimizer == "ax"`.
- `constraints.score_min` requires `objective.mode == "single"`.
- `strategy == "grid"` requires `optimizer == "wandb"`. (Ax has no native grid.)
- PSNR-based objectives still require an MSE metric (preserved from prior schema).

#### hpo.parameters

A list of typed parameter specs. Each entry sets `name`, `type`
(`float | int | categorical`), and exactly one of `bounds` (numeric range)
or `choices` (discrete values).

```jsonc
"parameters": [
  { "name": "hidden_layers", "type": "int", "choices": [1, 2, 3, 4] },
  { "name": "hidden_width",  "type": "int", "choices": [16, 32, 48, 64] },
  { "name": "learning_rate", "type": "float", "bounds": [1e-4, 1e-2], "scaling": "log" },
  { "name": "loss", "type": "categorical",
    "choices": ["L1", "L2", "L2Relative", "MAPE"], "ordered": false }
]
```

Type emission per backend:

| Spec shape                                 | W&B sweep entry                         | Ax parameter |
|---|---|---|
| `float` + `bounds` + `scaling: log`        | `{min, max, distribution: log_uniform_values}` | `RangeParameterConfig(scaling="log")` |
| `float` + `bounds`                         | `{min, max, distribution: uniform}`     | `RangeParameterConfig(scaling=None)` |
| `int` + `bounds`                           | `{min, max, distribution: int_uniform}` | `RangeParameterConfig` (int) |
| `int` + **contiguous** `choices` (e.g. `[1,2,3,4]`) | `{values: [...]}` | `RangeParameterConfig` (int) — Ax treats as ordered numeric |
| `int` + non-contiguous `choices` (e.g. `[16,32,48,64]`) | `{values: [...]}` | `ChoiceParameterConfig(is_ordered=True)` |
| `categorical` + `choices`                  | `{values: [...]}`                       | `ChoiceParameterConfig(parameter_type="str", is_ordered=ordered)` |

#### hpo.objective

Controls what the optimizer maximises.

| Key       | Type   | Default | Notes |
|-----------|--------|---------|-------|
| `mode`    | string | `"single"` | `"single"` (scalar formula) or `"multi"` (Ax-only; fixed -error / +speedup). |
| `formula` | object | `{ "name": "neg_error" }` | Only when `mode == "single"`. |

`formula.name` is one of the registry entries in `pipeline.objectives`
(see table below). All formulas are **maximised** — `neg_error` returns
`-error`, effectively minimising the configured error metric.

| `formula.name`               | Formula                                    |
|------------------------------|--------------------------------------------|
| `neg_error`                  | -error (MSE or FLIP)                       |
| `speedup_only`               | speedup                                    |
| `speedup_over_error`         | speedup / error                            |
| `speedup_log_error`          | speedup · (−log₁₀ error)                   |
| `log_speedup_scaled`         | log₁₀(speedup) / (1 + k · error)           |
| `log_speedup_psnr`           | log₁₀(speedup) · PSNR (MSE-only)           |
| `clamped_speedup_log_error`  | max(speedup − 1, 0) · (−log₁₀ error)       |
| `speedup_minus1_log_error`   | (speedup − 1) · (−log₁₀ error)             |
| `additive`                   | speedup − k · error                        |

`formula.k` (default `50.0`) is consumed only by `log_speedup_scaled` and
`additive`.

Multi-objective mode does **not** scalarise — Ax sees raw `error` (minimise)
and `speedup` (maximise) directly, and returns a Pareto frontier.

#### hpo.constraints

Up to three explicit, optional outcome constraints (Ax-only). All are numeric
thresholds; omit a key to disable that constraint, omit the whole block for none.

```jsonc
"constraints": {
  "speedup_min": 1.0,    // require speedup >= 1.0
  "error_max":   0.05,   // require error   <= 0.05
  "score_min":   0.5     // single-objective only: objective_score >= 0.5
}
```

| Key           | Constraint               | Valid in          |
|---------------|--------------------------|-------------------|
| `speedup_min` | `speedup >= value`       | single + multi    |
| `error_max`   | `error <= value`         | single + multi    |
| `score_min`   | `objective_score >= value` | **single only** |

- In **multi-objective** runs `speedup`/`error` are the objectives, so
  `speedup_min`/`error_max` constrain them directly; `score_min` is rejected
  (there is no scalar score).
- In **single-objective** runs the objective is `objective_score`; `score_min`
  constrains it, and `speedup_min`/`error_max` are reported to Ax as extra
  metrics so it can model the constraint.
- Trials that finish evaluation but violate a constraint get
  `status: constraint_violated` — recorded and plottable, but excluded from the
  feasible best / Pareto frontier. See [Trial status](#run-output).

#### hpo.wandb

| Key                | Type   | Default | Notes |
|--------------------|--------|---------|-------|
| `sweep_id`         | string | `null`  | Attach to an existing W&B sweep instead of creating one. |
| `early_terminate`  | object | `null`  | Forwarded verbatim to `wandb.sweep` (e.g. Hyperband). |

#### hpo.ax

Ax-specific configuration:

| Key                          | Type   | Default | Notes |
|------------------------------|--------|---------|-------|
| `warm_start_trials`          | list   | `[]`    | Hand-picked seed parameterizations attached as initial trials — see below. |
| `initialization_budget`      | int    | auto    | Number of initialization trials (center + Sobol) before BO starts — see below. |
| `initialization_random_seed` | int    | `null`  | Seed for the Sobol initialization draws (reproducible exploration). |
| `parallelism`                | int    | `1`     | Reserved (the runner currently issues one trial at a time). |

Future fields will let you select an Ax surrogate (GP, RF, ...) and
acquisition function (qNEHVI, qNEI, ...). Today the defaults
(`configure_optimization` with no model override) are used.

##### hpo.ax.initialization_budget

Controls how many **initialization trials** Ax runs before switching to Bayesian
optimization. Ax's default `bayes` strategy is `Center + Sobol + BO`; the budget
is the **total** number of initialization trials, counting the center point plus
the Sobol draws. For example `initialization_budget: 6` produces one center trial,
five Sobol trials, then BO for every trial after that. Raising it buys more
up-front exploration before the surrogate takes over — useful when the search
space is large or the objective/feasibility surface is bumpy.

- Applies to `strategy: "bayes"`. The `random` strategy is always fully Sobol
  (its budget is all `trials`), so this knob has no effect there.
- When unset, Ax picks the count automatically from the problem structure
  (roughly the parameter dimensionality — about 4–5 for a small space).
- `warm_start_trials` seeds **count toward** the budget: a budget of 6 with 2
  seeds runs those 2 seeds plus the center and enough Sobol to reach 6, then BO.
- `initialization_random_seed` makes the Sobol portion reproducible across runs.

##### hpo.ax.warm_start_trials

A list of explicit hyperparameter points that Ax attaches as **initial trials**
before its own Sobol/BO generation. Each seed is evaluated (train + render) like
any other trial, and its result is fed back to Ax as an observation.

```jsonc
"ax": {
  "warm_start_trials": [
    { "hidden_layers": 1, "hidden_width": 16, "hidden_act": "leaky_relu",
      "frequency_encoding_freqs": 0, "learning_rate": 0.01 }
  ]
}
```

**Why this exists.** Constrained BO (e.g. `constraints.speedup_min > 1`) can get
stuck when *no* initial candidate is feasible — the classic case is a shader with
little speedup headroom, where only the smallest architecture clears the
constraint. The Sobol/center initialization draws mid-size models, all infeasible,
and the surrogate then keeps proposing the same infeasible architecture while only
wiggling the one parameter it can model smoothly (learning rate), because:

- with zero feasible observations the constrained acquisition has no feasible
  incumbent to improve on, and
- the feasibility signal lives almost entirely on discrete/categorical
  architecture parameters (layers, width, frequency encoding), where a GP with
  only a handful of points has almost no gradient.

Seeding one believed-feasible point (e.g. the smallest architecture) gives BO a
feasible anchor and a real observation in the small-model corner, so it starts
exploring toward feasibility instead of stalling.

**Rules** (all enforced at config load):

- Requires `optimizer == "ax"` and a non-empty `hpo.parameters` search space.
- Each seed must specify **exactly** the tuned parameters (same names as
  `hpo.parameters`) — Ax requires a complete parameterization and silently accepts
  out-of-domain points, so both completeness and domain are validated up front.
- Each value must lie within that parameter's `bounds`/`choices`. In particular a
  seed can only reference architectures that are inside the configured search
  space; if the only feasible region is outside it, widen `hpo.parameters` first.
- Seeds count against `hpo.trials` (they are real evaluations, drained before the
  first Ax-generated trial). If you list more seeds than `trials`, only the first
  `trials` seeds run.

### logging

W&B is the **logger** — even when Ax drives the optimisation, every trial
opens a fresh W&B run so the dashboard, sync, and visualization stack work
uniformly. The optimizer choice (`hpo.optimizer`) is orthogonal.

```jsonc
"logging": {
  "wandb": {
    "project": "ma-lsfss",
    "entity":  null,
    "tags":    ["pipeline", "mlp"],
    "mode":    "online"     // "online" | "offline" | "disabled"
  }
}
```

For Ax-driven runs, all trials share a synthesised W&B group
`ax_<run-id>` so they cluster together in the W&B UI. The
`paths.sweep_id_file` (`sweep/sweep_id.txt`) holds either the real W&B
sweep id (W&B mode) or the synthesised `ax-<run-id>` token (Ax mode);
`summary.json` also records `optimizer: "wandb" | "ax"`.

### evaluation

| Key                       | Type     | Default     | Notes |
|---------------------------|----------|-------------|-------|
| `trajectory`              | object   | linear time | Replay trajectory (see source). |
| `metric`                  | string   | `"mse_gpu"` | `mse_gpu`, `mse_cpu`, `rmse_gpu`, `rmse_cpu`, `mrse_gpu`, `mrse_cpu`, `flip_gpu`, `flip_cpu`. RMSE = `sqrt(MSE)`; MRSE is the mean relative squared error `(ref−cand)²/(ref²+0.01)`. |
| `correctness_resolution`  | `[w, h]` | render res  | Overrides the evaluation resolution for **both** timing and correctness, so render time and error are measured at the same resolution. Unset → evaluate at `render` resolution. Dataset collection always uses `render`. |
| `image_trajectory_point`  | float    | `0.0`       | `[0,1]` → still-image frame index. |
| `save_reference_image`    | bool     | `true`      | Save `reference.exr` per trial. |
| `save_inference_image`    | bool     | `true`      | Save `inference.exr` per trial. |
| `startup_frames`          | int      | `100`       | Discarded renders **once before the first step** of each candidate's timing pass (GPU clock ramp-up). |
| `warmup_per_step`         | int      | `10`        | Discarded renders before timing each step. |
| `measurement_frames`      | int      | `50`        | Timed renders per step. |
| `reference`               | object   | see below   | Once-per-run reference timing — see [evaluation.reference](#evaluationreference). |

**Timing methodology.** The reference shader's render time is identical for
every candidate, so it is measured **once per run** (after dataset
preparation, right before the sweep) with the `evaluation.reference` frame
budget and stored in `reference_eval_report.json` at the run root. Every
trial then times only its own candidate and reuses the stored per-step
reference means as the speedup denominator — less compute per trial, and
speedups are directly comparable across trials because they share the exact
same reference numbers. `startup_frames` renders discarded frames once before
the first trajectory step (for the reference pass and for each candidate) so
GPU clocks ramp up without needing a large `warmup_per_step`. Correctness is
unaffected: the reference image is still rendered once per step for every
candidate. Per-trial `eval_report.json` files keep the full
`reference_time_ms_*` fields (identical across trials) plus
`reference_time_source: "precomputed"` for backward compatibility. Caveat:
reference and candidate timings are taken at different moments, so a GPU
clock/thermal shift during a long sweep would bias speedups — use
`remeasure_after_sweep` to check for such drift.

#### evaluation.reference

| Key                     | Type | Default | Notes |
|-------------------------|------|---------|-------|
| `startup_frames`        | int  | `100`   | Discarded renders before the first step of the reference pass. |
| `warmup_per_step`       | int  | `10`    | Discarded renders before timing each step. |
| `measurement_frames`    | int  | `200`   | Timed renders per step (deliberately larger than the per-candidate budget). |
| `remeasure_after_sweep` | bool | `false` | Drift check: re-measure the reference with identical settings after all trials and write `reference_eval_report_post.json` including a `drift_vs_initial` block (overall + per-step relative deltas; a warning is logged above ±5%). Diagnostic only — speedups always use the initial measurement. |

### checkpoint

Opt-in dump of **intermediate MLP weights** during training, for experiments
that inspect how weights evolve rather than only the final model. **MLP backend
only** — the LUT and PySR backends ignore this section.

| Key       | Type  | Default | Notes |
|-----------|-------|---------|-------|
| `enabled` | bool  | `false` | Master switch. When `false` there is **zero overhead** — no GPU readback and no disk I/O (see below). |
| `base`    | float | `2.0`   | Logarithmic spacing. Must be `> 1.0`. |

When enabled, the model is serialised and written at the end of epochs
`ceil(base**k)` for `k = 0, 1, 2, …` (deduped), capped at the run's maximum
possible epoch count. `base = 2.0` checkpoints at epochs 1, 2, 4, 8, 16, …;
`base = 1.5` at 1, 2, 3, 4, 6, 8, 12, 18, …. Each checkpoint is written to the
trial directory as `weights_epoch<NNNNN>.json` (same content as the final
`weights.json`, zero-padded so files sort by epoch). The final post-training
`weights.json` is always written regardless of this setting.

**Zero overhead when disabled.** The GPU→CPU weight download happens exclusively
inside `model.serialize()`. When `checkpoint.enabled` is `false`, no per-epoch
callback is installed, so `serialize()` is never called mid-training and the
training loop performs no extra readback or disk writes — the only cost is a
single `is not None` check per epoch. When enabled, the download runs **only on
scheduled epochs** (non-scheduled epochs cost one set lookup).

## Experiment inheritance

A folder of configs may include `*.experiment.json` parent files. Children
reference their parent via `"experiment": "<key>"` and a deep-merge applies
the child over the parent (dict values recurse, lists/scalars/`null`
replace wholesale). See `src/pipeline/experiments.py` for the resolver.

The `configs/dataset/`, `configs/objectives/`, and `configs/examples/`
suites all use this pattern: each parent contains the full schema; the
children only set their distinguishing knobs (e.g. `objective.formula.name`,
`dataset.train_samples`).

## Output layout

When more than one run is dispatched (list/auto `target_function`, or a
directory of configs), the pipeline creates an additional suite folder
alongside the individual run folders.

```
output/runs/<shader-id>_<target>_<YYYY-MM-DD_HHMMSS>_<hex4>/
├── run.log                     # full Logger output
├── config.json                 # verbatim input
├── resolved_config.json        # after defaults
├── trajectory.json             # resolved evaluation trajectory samples
├── reference_eval_report.json       # shared reference timing (per-step stats)
├── reference_eval_report_post.json  # only with reference.remeasure_after_sweep
├── shaders/
│   ├── <id>_collect.slang                    # data-collection variant
│   ├── <id>_infer.slang                      # MLP base inference template
│   ├── <id>_infer_<trial_id>.slang           # MLP per-trial shader
│   ├── <id>_lut_fill.slang                                  # LUT GPU-fill shader
│   ├── <id>_lut_infer_<sampling>_<trial_id>.slang           # LUT per-trial inference shader
│   └── <id>_pysr_infer_<trial_id>.slang                     # PySR per-candidate inference shader
├── dataset/
│   ├── dataset.npz             # train + validation arrays
│   └── stats.json              # per-column min/mean/max
├── sweep/
│   ├── sweep_id.txt            # W&B sweep id  OR  "ax-<run-id>"
│   ├── trials.json             # per-trial outcomes (status, metrics)
│   ├── best.json               # best trial — Ax single-objective only
│   ├── pareto_frontier.json    # feasible Pareto frontier (multi-objective + always for PySR)
│   ├── pysr/                   # PySR: hall-of-fame CSV + Julia search logs
│   └── trials/
│       └── trial_<trial_id>/   # trial_id is wandb.run.id (W&B), trial_NNNN (Ax), or trial_pysr_NNNN
│           ├── hparams.json                    # MLP/LUT trial hyperparameters
│           ├── candidate.json                  # PySR: chosen expression(s) + complexity/loss/score
│           ├── weights.json                    # MLP: serialised weights
│           ├── weights_epoch<NNNNN>.json        # MLP: intermediate weights (only with checkpoint.enabled)
│           ├── model_initializer_autogen.h     # MLP: defines for this trial
│           ├── lut.npz                         # LUT: data + geometry + Mapping
│           ├── reference.exr
│           ├── inference.exr
│           ├── error_map.exr                   # FLIP only
│           ├── eval_report.json
│           └── error.txt                       # only on trial failure
└── summary.json                # run-level summary (backend, optimizer, trials)
```

Per-trial directories are named after the trial id — `trial_<wandb-run-id>`
for W&B-driven trials, `trial_<NNNN>` for Ax-driven trials. The mapping
between trial ids and W&B run ids (in the Ax case) is implicit through
the per-trial wandb runs all sharing the synthesised group label
`ax_<run-id>`.

## Replay Trial Videos

Render a persisted trial along the evaluation trajectory.

```bash
uv run tools/render_video.py output/runs/<run-id>
```

Optional flags: `--trial-id <id>`, `--fps 15`, `--width 1024`, `--height 1024`.
Video output defaults to `<run>/generated/video.mp4` (H.264 via `libx264`).

## Adding a new model backend

1. Create `src/pipeline/<name>_stage.py` exporting a class that
   implements the `ModelStage` Protocol from
   [`src/pipeline/surrogate.py`](../src/pipeline/surrogate.py):

   ```python
   class MyBackend:
       name = "my-backend"

       def optimize(self, ctx: ModelContext) -> HpoResult:
           ...
   ```

   Inside `optimize`, build an `HpoSpec` from `ctx.config.hpo` and call
   `pipeline.hpo.run_hpo(spec=..., ctx=..., trial_fn=..., backend_name=self.name)`.
   The runner owns the trial loop, W&B logging, and Ax/W&B selection;
   your `trial_fn` only does the model-specific build/train/evaluate work.

2. Register it inside `surrogate._bootstrap()`:

   ```python
   from .my_stage import MyBackend
   register_backend("my-backend", MyBackend)
   ```

3. Use the shared `evaluation_stage.run_evaluation(...)` helper to
   evaluate each candidate. It handles renderer construction, metric
   resolution, image dumps and the eval report.

The `ModelContext` exposes the dataset payload, device, run paths,
shader config, target info, evaluation trajectory, and the per-run
inference shader path. The per-trial `TrialContext` additionally carries
the active wandb run.

### Adding a new backend to video replay

Video replay uses a separate loader registry in `src/visualization/surrogates.py`.

```python
register_surrogate_loader("my-backend", _load_my_backend)
```

## Reproducibility

- `config.json` and `resolved_config.json` are written before the
  pipeline does any GPU work.
- The dataset is dumped to `dataset.npz` regardless of whether it was
  freshly collected or loaded; downstream re-runs can reuse it via
  `dataset_path`.
- Every trial captures its hyperparameters, weights/LUT data, generated
  header (MLP) and eval report.
- `summary.json` lists every trial with its status and metrics so failed
  and infeasible trials remain visible. The top-level `optimizer` field
  disambiguates W&B-driven from Ax-driven runs.

### Trial and run status

Both trials (`sweep.trials[].status`) and the run (top-level `status`) use the
same three-state vocabulary:

| Status                | Trial meaning                                  | Run meaning                              |
|-----------------------|------------------------------------------------|------------------------------------------|
| `succeeded`           | Finished, all constraints satisfied. Eligible for best / Pareto. | ≥1 trial `succeeded`. |
| `constraint_violated` | Finished with metrics but violates a constraint. Plotted, excluded from best / Pareto. | Trials evaluated but none feasible. |
| `error`               | Technical crash / compile error; no metrics.   | All trials errored, or a pre-trial failure. |

For multi-objective runs `best_trial_id` is `null` (the Pareto frontier is the
result); `sweep.pareto` / `pareto_frontier.json` hold the feasible frontier.

## Error handling

- Pre-flight failures (missing files, invalid config, target function
  not found, target not float-only) abort with exit code 2 before any
  output is written.
- Trial-level failures (compile errors, OOM, training failures) are
  caught at the trial boundary, logged with category
  `LogCategory.COMPILATION`, marked with `status: error` in the W&B run
  summary and recorded in `summary.json`. The HPO loop continues:
  - W&B: the trial is recorded as `status: error` and the sweep continues.
  - Ax: `client.mark_trial_failed(...)` is called and the GP avoids the
    failure region for future suggestions. (A `constraint_violated` trial is
    *completed* with its real metrics instead, so Ax learns the boundary.)
- `Ctrl-C` aborts cleanly with exit code 130 and still writes
  `summary.json`.
