# Automatic Shader Function Level of Detail using Neural Networks and Symbolic Regression

## Scope
This repo contains the code for my master's thesis in computer science. The goal is to automatically optimize graphic shaders by replacing a subroutine with a cheap-to-compute surrogate. I will evaluate the following surrogates:
- Lookup tables (baseline)
- Symbolic Regression (using PySR)
- MLPs (using RTXNS)

Shaders will be collected from Shadertoy and converted to slang for compatibility with my renderer.

For research purposes, experiments need to be reproducable.

## Structure
| Location       | Description |
|----------------|------------------|
| `samples/`     |  small example scripts for specific parts of the project |
| `src/`         | implemented modules |
| `tests/`       |  |
| `benchmarks/`  |  |
| `tools/`       | tools for converting shadertoys, etc |
| `docs/`        | documentation |
| `shadertoys/`  | original shader dataset in GLSL |
| `slangtoys/`   | converted shader dataset in slang |
| `media/a/`     | textures, envmaps, etc for the shaders |

## Package Manager
Use `uv` for all Python dependency management. Never use `pip`, `python`, or `python3` directly.
- Run scripts: `uv run samples/LUT/lut_example.py` (always `uv run`, never `python`)
- Add deps: `uv add <pkg>`
- Sync env: `uv sync`

## Running the project
`uv run main.py --config configs/example_mlp.json`

## Testing
`uv run pytest`

## Linting
`uv tool run ruff check`

## Commit Messages
Use Conventional Commits format: `feat:`, `fix:`, `chore:`, `refactor:`, etc.

## Cross-platform paths
- Always use forward slashes `/` in config files and JSON
- Use `pathlib.Path` for path handling in code, never string concatenation
- Never hardcode absolute paths
- Some slangpy functions only work with posix-style paths: `spy.Module.load_from_file(device, (sample_dir / "shader.slang").as_posix())`