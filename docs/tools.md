# Tools

Helper scripts in `tools/`. Every tool prints its full set of options with
`--help`.

## Browsing results

### run_dashboard.py

Web dashboard for browsing and comparing every run in an output directory:

```bash
uv run tools/run_dashboard.py output/
```

By default only the 50 most recent runs are loaded (rounded up to whole suites).
Pass `--max-runs N` to change the limit, or `--max-runs 0` to load everything.
`--port` and `--host` set where the server listens (default `127.0.0.1:8050`).

To open the dashboard directly on a single run in its detail view, pass the run
directory:

```bash
uv run tools/run_dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
```

If B2 credentials are configured, remote runs are listed as well, see
[b2-storage.md](b2-storage.md#6--dashboard-remote-listing).

### view_candidate.py

Renders the trained candidates of a run in a window and switches between them,
with the reference shader as the first entry. Useful for inspecting surrogates
and for capturing a single frame in Nsight Graphics (GPU Trace):

```bash
uv run tools/view_candidate.py output/runs/<run>
uv run tools/view_candidate.py output/runs/<run> --trial trial_0003 --time 3.0
uv run tools/view_candidate.py output/runs/<run> --list   # print trials and exit
```

Controls: `ESC` exit · `SPACE` pause/resume · `LEFT`/`RIGHT` previous/next entry ·
`R` reset iTime · `H` hide the overlay · `T` toggle GPU timing readback.

### render_video.py

Renders one trial along the run's evaluation trajectory and writes an MP4 with
reference, candidate and error panels:

```bash
uv run tools/render_video.py output/runs/<run>                    # best trial
uv run tools/render_video.py output/runs/<run> --trial-id <trial> --error-mode flip
```

The video is written to `<run>/generated/video.mp4` unless `--output` is given.

### render_compare_video.py

Renders a labeled comparison video of several runs from a JSON job spec. The
dashboard's compare view writes the spec and launches this tool; the spec format
is documented in the script's docstring.

```bash
uv run tools/render_compare_video.py spec.json
```

### evaluate_candidate.py

Re-runs the evaluation of an already trained candidate, for example on a
different trajectory, at a different resolution or with a manually edited
shader. Results go to `<run>/analysis/<trial>/`; the original run files are not
modified.

```bash
uv run tools/evaluate_candidate.py output/runs/<run> <trial>
uv run tools/evaluate_candidate.py output/runs/<run> <trial> --trajectory other_run/trajectory.json
```

## Shaders

### convert_shadertoy.py

Converts Shadertoy `shader.json` files from GLSL to per-renderpass Slang files.
Accepts a single file or a directory:

```bash
uv run tools/convert_shadertoy.py --input shadertoys --output slangtoys
```

See [convert_shadertoys.md](convert_shadertoys.md) for details.

### shadertoy_browser.py

Interactive viewer that scans `slangtoys/` and switches between the converted
shaders while the window is open:

```bash
uv run tools/shadertoy_browser.py
```

Controls: `ESC` exit · `SPACE` pause/resume · `LEFT`/`RIGHT` previous/next shader ·
`R` reset iTime. Pass `--slangtoys <dir>` to use a different directory and
`--width`/`--height` to set the window size (remembered for later runs).

### Shader analysis

Two tools help choose and explain a target function. Both write to `output/`.

```bash
# Call graph rooted at mainImage, with the subtree the surrogate replaces marked
uv run tools/call_graph_figure.py XdsGDB TraceOcean

# Per-pixel heat map of how often a function is called in one frame
uv run tools/function_invocations.py XdsGDB TraceOcean --time 3.0
```

### generate_differentiable_shader.py

Generates the differentiable compute shader used for image-space training. Every
function on the call path to the target becomes `[Differentiable]` and the target
body is replaced by an MLP forward pass:

```bash
uv run tools/generate_differentiable_shader.py \
    --shader slangtoys/lt2GRD/renderpass_0.slang --target calcIrradiance
```

The result is written once to `slangtoys-diff/<shader>/<target>/differentiable.slang`
and may be edited by hand afterwards. Pass `--force` to regenerate it.

## Stable GPU clocks

Render time measurements vary with GPU boost clocks. These scripts lock the GPU
and memory clocks with `nvidia-smi` (highest memory clock, second-highest GPU
clock) and reset them afterwards. On Linux they call `nvidia-smi` through `sudo`.

```bash
uv run tools/lock_stable.py
uv run tools/unlock_stable.py
```

## Shader assets on B2

`download_shadertoy.py` and `upload_shadertoy.py` sync the shader dataset with a
Backblaze B2 bucket. They need your own bucket and credentials, see
[b2-storage.md](b2-storage.md#9--shader-assets).
