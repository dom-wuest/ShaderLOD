# Shadertoy Slang Cross-Compiler

## Required tools

The converter requires these command line tools to be installed and available in `PATH`:

- `glslangValidator`
- `spirv-cross`
- `slangc`

## CLI usage

Convert all shaders under `shadertoys/<id>/shader.json` into `slangtoys/<id>/`:

```bash
uv run tools/convert_shadertoy.py
```

Convert a single shader:

```bash
uv run tools/convert_shadertoy.py --input shadertoys/Xds3zN/shader.json --output slangtoys
```

Example:

```bash
uv run tools/convert_shadertoy.py --input shadertoys/Xds3zN/shader.json
```

Output layout:

```text
slangtoys/<shader_id>/
  shader.json
  renderpass_0.slang
  renderpass_1.slang
  ...
```

On success the CLI prints:

- Shadertoy URL (for example `https://www.shadertoy.com/view/Xds3zN`)
- short shader summary (`name`, `author`, pass count, warning count)
- output directory

Warnings are emitted for unsupported input types (for example audio/musicstream). The tool still attempts conversion using a fallback `sampler2D`.

## Python interface

Use the converter from other scripts:

```python
from pathlib import Path
from tools.convert_shadertoy import convert_shader

result = convert_shader(
    Path("shadertoys/Xds3zN/shader.json"),
    Path("slangtoys"),
    validate=True,
)
print(result.url, result.output_dir)
```

## Run Converted Shadertoys Interactively

After conversion, launch a windowed app directly from the generated `shader.json`:

```bash
uv run samples/RenderApps/shadertoy_windowed_config.py --config slangtoys/4slGD4/shader.json
```

Notes:
- The sample auto-selects the `image` pass and loads `renderpass_<idx>.slang`.
- Supported inputs are attached from local `media/` assets (textures, cubemaps, volumes).
- Missing or unsupported resources are reported as warnings at startup.
