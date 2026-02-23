# MA - Learned Surrogates For Shader Subroutines

## Setup

### Requirements
- **uv package manager** - This project uses [uv](https://docs.astral.sh/uv/) for Python package management
- **GPU with Cooperative Vector Extension support** - Required for running neural shader operations

### Dependencies
This project requires Python 3.10 or higher and the following dependencies:
- `imageio>=2.37.2`
- `imageio-ffmpeg>=0.6.0`
- `matplotlib>=3.10.8`
- `numpy>=2.2.6`
- `pillow>=12.1.0`
- `slangpy==0.38.1`

### Environment Sync
To set up the development environment, run:
```bash
uv sync
```

This will create a virtual environment and install all required dependencies as specified in `pyproject.toml`.

For full development tooling setup (Git hooks, notebook stripping, formatter checks, commit message checks), run:
```bash
uv run tools/setup.py
```

### VS Code Setup
Use the OS-specific workspace file so IntelliSense picks the correct virtual environment automatically:

- Windows: open `project.windows.code-workspace`
- Linux: open `project.linux.code-workspace`

Recommended VS Code extensions:

- Python (`ms-python.python`)
- Slang language (`shader-slang.slang-language-extension`)
- Ruff (`charliermarsh.ruff`)

### Development Tooling

The repository uses Git hooks (`prek` + `.pre-commit-config.yaml`) for:
- `ruff-format --check` on Python files
- `nbstripout` on notebooks
- `commitizen` commit message validation (`commit-msg` hook)

Install hooks and filters with:
```bash
uv run tools/setup.py
```

Run all hooks manually:
```bash
uv run --group dev prek run --all-files
```

### Versioning And Changelog

Commitizen is configured to:
- enforce Conventional Commits on commit messages,
- bump project version from `pyproject.toml`,
- update `CHANGELOG.md` automatically when bumping.

Use:
```bash
uv run --group dev cz bump
```

Recommended global install:
```bash
uv tool install commitizen
```
Then:
```bash
cz bump
```

### Jupyter Notebook Output Stripping

To manually clean outputs from all notebooks:
```bash
uv run --group dev nbstripout **/*.ipynb
```

## Documentation
For detailed examples, see [docs/samples.md](docs/samples.md).

## Shadertoys
To use Shadertoys in this project, the need to be cross-compiled from GLSL to Slang. We provide a `convert_shadertoy.py` script to do this, see [docs/convert_shadertoys.md](docs/convert_shadertoys.md)

To run a converted Shadertoy interactively from its `shader.json`, use:
```bash
python samples/RenderApps/shadertoy_windowed_config.py --config slangtoys/4slGD4/shader.json
```

## License
For more information see [LICENSE](LICENSE).

### RTXNS SDK
*This software contains source code provided by NVIDIA Corporation.*

As part of this project, source code from NVIDIAs [RTXNS SDK](https://github.com/NVIDIA-RTX/RTXNS) is used. For more information see [ATTRIBUTION.md](ATTRIBUTION.md)
