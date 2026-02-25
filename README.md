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

## Tests
Tests are placed in a top-level `tests/` directory (common Python project layout), while reusable runtime code stays in `src/`.

Install dev dependencies:
```bash
uv sync --group dev
```

Run the test suite:
```bash
uv run pytest
```

Run only the parallel reduction tests:
```bash
uv run pytest tests/test_parallel_reduction.py
```

## Contribution
Development setup, tooling, commit conventions, formatting, and notebook-output handling are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation
For detailed examples, see [docs/samples.md](docs/samples.md).

## Shadertoys
To use Shadertoys in this project, the need to be cross-compiled from GLSL to Slang. We provide a `convert_shadertoy.py` script to do this, see [docs/convert_shadertoys.md](docs/convert_shadertoys.md)

To run a converted Shadertoy interactively from its `shader.json`, use:
```bash
uv run samples/RenderApps/shadertoy_windowed_config.py --config slangtoys/4slGD4/shader.json
```

## License
For more information see [LICENSE](LICENSE).

### RTXNS SDK
*This software contains source code provided by NVIDIA Corporation.*

As part of this project, source code from NVIDIAs [RTXNS SDK](https://github.com/NVIDIA-RTX/RTXNS) is used. For more information see [ATTRIBUTION.md](ATTRIBUTION.md)
