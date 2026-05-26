# Ax sample — multi-objective + constrained hyperparameter optimization

These four scripts show how to use [Ax](https://ax.dev) (Meta's adaptive
experimentation platform, BoTorch-backed) as a drop-in replacement for W&B
sweeps when you need **multiple objectives** and/or **constraints** — both of
which W&B sweeps can only handle by folding everything into a single scalar.

All demos use synthetic test functions, no GPU, no slangpy. Each one writes a
PNG to `samples/Ax/out/`.

## Quick map back to your real workflow

| Real concept           | Demo analogue              |
|------------------------|----------------------------|
| MLP error              | `f1` (minimize)            |
| MLP speedup            | `f2 = -speedup` (minimize) |
| Quality floor          | outcome constraint `q >= floor` |
| Resource budget        | parameter constraint `x1 + x2 <= k` |

The point is to see the **API shape**: once you have it, replacing the
synthetic objectives with `train_mlp(...)` calls is a small edit.

## Scripts

| Script | What it shows |
|---|---|
| [demo_1d_single_objective.py](demo_1d_single_objective.py) | Minimum viable example: 1D Forrester, single objective, no constraints. Confirms Ax works and produces a plot. |
| [demo_2d_single_objective_constrained.py](demo_2d_single_objective_constrained.py) | 2D Branin with both kinds of constraints: a **parameter constraint** (linear, enforced exactly) and an **outcome constraint** (modelled from observed metric values). |
| [demo_2d_multi_objective.py](demo_2d_multi_objective.py) | 2D ZDT1, two competing objectives. Demonstrates `get_pareto_frontier()` — Ax returns the trade-off curve instead of a single point. |
| [demo_2d_multi_objective_constrained.py](demo_2d_multi_objective_constrained.py) | Combines the two: multi-objective + outcome constraint. Closest to your error/speedup/quality-floor use case. |
| [demo_1d_surrogate_evolution.py](demo_1d_surrogate_evolution.py) | Visualizes the GP surrogate (posterior mean + uncertainty band) at several points during 1D BO, matching the explainer figure on the Ax website. Uses `client.predict()`. |

## Running

```powershell
uv run python samples/Ax/demo_1d_single_objective.py
uv run python samples/Ax/demo_2d_single_objective_constrained.py
uv run python samples/Ax/demo_2d_multi_objective.py
uv run python samples/Ax/demo_2d_multi_objective_constrained.py
```

Each runs in a few seconds to ~1 minute (BoTorch GP fits get slower as the
trial count grows). Output PNGs land in `samples/Ax/out/`.

## API cheat sheet

The modern Ax API (Ax 1.x) used here:

```python
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig

client = Client()
client.configure_experiment(
    parameters=[
        RangeParameterConfig(name="x1", parameter_type="float", bounds=(0.0, 1.0)),
        RangeParameterConfig(name="x2", parameter_type="float", bounds=(0.0, 1.0)),
    ],
    parameter_constraints=["x1 + x2 <= 1.0"],   # linear in parameters, enforced exactly
)
client.configure_optimization(
    objective="-f1, -f2",                       # "-" = minimize; comma = multi-objective
    outcome_constraints=["q >= 0.5"],           # learned from observed q values
)

for _ in range(N):
    trials = client.get_next_trials(max_trials=1)
    for trial_index, params in trials.items():
        result = my_eval(**params)              # dict {metric_name: value}
        client.complete_trial(trial_index=trial_index, raw_data=result)

# Single-objective:
best_params, prediction, _, _ = client.get_best_parameterization()

# Multi-objective:
frontier = client.get_pareto_frontier()         # list of (params, metrics, idx, arm_name)
```

### Notes on the API

- **Minimize vs maximize**: prepend `-` to the metric name in `objective=...`. So `"-error"` minimizes `error`. The metric name in `raw_data` stays unsigned (`"error"`).
- **Parameter constraints** are *linear* in the parameters and enforced exactly during candidate generation — infeasible candidates are never sampled.
- **Outcome constraints** are *learned* from observed metric values, just like the objectives. They steer the optimizer toward feasible regions but the early trials can violate them.
- `get_pareto_frontier` returns metrics as `(mean, sem)` tuples when `use_model_predictions=True` (the default). The helpers above handle either form.
- BoTorch may print numerical warnings (`A not p.d.`, `Optimization failed`) once the surrogate has converged tightly around the optimum. They're noise, not errors.

## Replacing your W&B sweep

Sketch — for your real hyperparameter search this is roughly what an Ax loop
would look like:

```python
client = Client()
client.configure_experiment(
    parameters=[
        RangeParameterConfig("num_hidden_layers", parameter_type="int", bounds=(1, 5)),
        RangeParameterConfig("hidden_width",     parameter_type="int", bounds=(16, 64)),
        RangeParameterConfig("lr",               parameter_type="float", bounds=(1e-4, 1e-1), scaling="log"),
        ...
    ],
)
client.configure_optimization(
    objective="-flip_error, speedup",
    outcome_constraints=["flip_error <= 0.05"],   # quality floor
)

for _ in range(NUM_TRIALS):
    for trial_idx, params in client.get_next_trials(max_trials=1).items():
        metrics = train_and_eval_mlp(**params)    # dict with flip_error + speedup
        client.complete_trial(trial_index=trial_idx, raw_data=metrics)

for params, metrics, _, _ in client.get_pareto_frontier():
    print(params, metrics)
```
