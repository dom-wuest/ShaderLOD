# MA - Learned Surrogates For Shader Subroutines

## Setup

Install dependencies via [uv](https://docs.astral.sh/uv/):
```bash
uv sync
```

Run an example script:
```bash
uv run samples/RenderApps/windowed_example.py
```

## Tests and Benchmarks
Tests are placed in a top-level `tests/` directory, benchmarks are in then `benchmarks/` directory.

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

## Contribution
Development setup, tooling, commit conventions, formatting and more are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation
For detailed examples, see [docs/samples.md](docs/samples.md).

## Visualization
To browse every run in an output directory, use:
```bash
uv run tools/dashboard.py output/
```
By default only the 50 most recent runs are loaded (rounded up to whole suites);
pass `--max-runs N` to change the limit, or `--max-runs 0` to load everything.

To open the dashboard directly on a single run (in its detail/inspector view),
pass the run directory:
```bash
uv run tools/dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
```

## Shadertoys
To use Shadertoys in this project, the need to be cross-compiled from GLSL to Slang. We provide a `convert_shadertoy.py` script to do this, see [docs/convert_shadertoys.md](docs/convert_shadertoys.md)

To run a converted Shadertoy interactively from its `shader.json`, use:
```bash
uv run samples/RenderApps/shadertoy_windowed_config.py --config slangtoys/4slGD4/shader.json
```

## License
For more information see [LICENSE](LICENSE).

## Attribution
*This software contains source code provided by NVIDIA Corporation.*

As part of this project, source code from NVIDIAs [Falcor](https://github.com/NVIDIAGameWorks/Falcor) and [RTXNS SDK](https://github.com/NVIDIA-RTX/RTXNS) is used. For more information see [ATTRIBUTION.md](ATTRIBUTION.md)
