# Automatic Shader Function Level of Detail using Neural Networks and Symbolic Regression

## Setup

Install dependencies via [uv](https://docs.astral.sh/uv/):
```bash
uv sync
```

## Pipeline

The heart of this project is the surrogate-training pipeline (entry point
`main.py`). Given a single JSON config it takes a shader subroutine, collects a
training dataset by rendering the shader, fits a surrogate model (MLP, LUT, or
PySR symbolic regression) under a hyperparameter optimiser, and evaluates every
trial against the canonical shader — writing datasets, weights, generated
shaders and eval reports into a self-contained run folder.

```bash
uv run main.py --config configs/example_mlp.json
```

`--config` also accepts a directory, running all `*.json` files inside
sequentially.

The pipeline is documented in full — config schema, model backends, output
layout, reproducibility — in [docs/pipeline.md](docs/pipeline.md).

## Tools

A set of helper scripts lives in `tools/`.

### Dashboard
To browse every run in an output directory:
```bash
uv run tools/run_dashboard.py output/
```
By default only the 50 most recent runs are loaded (rounded up to whole suites);
pass `--max-runs N` to change the limit, or `--max-runs 0` to load everything.

To open the dashboard directly on a single run (in its detail/inspector view),
pass the run directory:
```bash
uv run tools/run_dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
```

### Shadertoy Browser
An interactive viewer that scans the `slangtoys/` directory and lets you switch
between converted shaders while the window is open:
```bash
uv run tools/shadertoy_browser.py
```
Controls: `ESC` exit · `SPACE` pause/resume · `LEFT`/`RIGHT` prev/next shader ·
`R` reset iTime. Pass `--slangtoys <dir>` to point at a different directory.

### convert_shadertoy
To use Shadertoys in this project they need to be cross-compiled from GLSL to
Slang. `convert_shadertoy.py` converts one or many `shader.json` files into
per-renderpass Slang files:
```bash
uv run tools/convert_shadertoy.py --input shadertoys --output slangtoys
```
See [docs/convert_shadertoys.md](docs/convert_shadertoys.md) for details.

### download_shadertoy
To fetch shader assets (slangtoys, shadertoys, media) from Backblaze B2:
```bash
# Download one shader:
uv run tools/download_shadertoy.py --shader-id Xds3zN

# Download every shader found on the remote (skips those already local):
uv run tools/download_shadertoy.py
```

## Tests and Benchmarks
Tests are placed in a top-level `tests/` directory, benchmarks are in the
`benchmarks/` directory.

Install dev dependencies:
```bash
uv sync --group dev
```

Run the test suite:
```bash
uv run pytest
```

Run a benchmark:
```bash
uv run pytest benchmarks/benchmark_mse.py
```

## Documentation
For detailed examples, see [docs/samples.md](docs/samples.md).

## Contribution
Development setup, tooling, commit conventions, formatting and more are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

## License
For more information see [LICENSE](LICENSE).

## Attribution
*This software contains source code provided by NVIDIA Corporation.*

As part of this project, source code from NVIDIAs [Falcor](https://github.com/NVIDIAGameWorks/Falcor) and [RTXNS SDK](https://github.com/NVIDIA-RTX/RTXNS) is used. For more information see [ATTRIBUTION.md](ATTRIBUTION.md)
