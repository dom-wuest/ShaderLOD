# Context Reuse Benchmark

This experiment measures whether reusing SlangPy context (`device` + loaded module/texture) changes runtime or final training result for the same MLP configuration.

## Files

- `experiments/ContextReuseBenchmark/ContextReuseBenchmark.py`
- `experiments/ContextReuseBenchmark/context_reuse_training.slang`
- `experiments/ContextReuseBenchmark/context_reuse_target.jpg`

_the image is property of @KIT Karlsruhe mastodon.social channel_
[found here](https://www.google.com/url?sa=t&source=web&rct=j&url=https%3A%2F%2Fmastodon.social%2F%40KIT_Karlsruhe&ved=0CBYQjRxqFwoTCLD62ZDE1JIDFQAAAAAdAAAAABAI&opi=89978449)

## Benchmark Design

Each repetition executes four runs in this strict order:

1. `warmup-different-config`
2. `target-reuse-from-different`
3. `target-fresh-context`
4. `target-reuse-from-same`

### Why the warmup run exists

The warmup run uses a different model config so that run 2 can explicitly reuse context from a *different* config.

### Comparison runs

Only these three runs are compared for final analysis:

- `target-reuse-from-different`
- `target-fresh-context`
- `target-reuse-from-same`

## Current Default Settings

- Repetitions: `5`
- Target config: `num_hidden_layers=3`, `hidden_width=64`
- Warmup config: `num_hidden_layers=2`, `hidden_width=32`

## Metrics Logged to W&B

Per-epoch:

- `train/loss`
- `train/epoch_duration_s`
- `train/throughput_msamples_s`
- `train/samples_per_epoch`

Per-run summary:

- `score` (`train/final_loss`)
- `run/total_duration_s`
- `train/run_duration_s`
- `train/avg_throughput_msamples_s`
- `setup/context_setup_s`

## Run

```bash
python experiments/ContextReuseBenchmark/ContextReuseBenchmark.py
```


## Notes

- Context reuse is process-local. It is valid within a single Python execution of this benchmark.
- The script prints per-case averages across the 5 repetitions at the end.
