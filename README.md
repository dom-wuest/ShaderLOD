# Automatic Shader Function Level of Detail using Neural Networks and Symbolic Regression

Code for my master's thesis in computer science.

Procedural fragment shaders are often expensive to evaluate. Shader level of
detail (LOD) derives progressively cheaper versions of a shader while keeping
the output perceptually close to the original. This project takes a data-driven
approach at the granularity of **functions**: pick a subroutine, record its
input-output pairs while rendering, fit a cheap approximation, and measure the effect
on render time and image error.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline_overview-dark.png">
  <img alt="Pipeline: collect training data, propose a candidate, fit it, evaluate performance and correctness" src="docs/assets/pipeline_overview-light.png">
</picture>

## Levels of detail

Each level replaces the same function with a cheaper approximation, in this case a small neural network. Further to the right, the approximation is coarser and the image error grows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lod_levels-dark.png">
  <img alt="Renders and FLIP error maps of four levels of detail with their render times, above the reference render and plots of FLIP error and render time per Pareto index" src="docs/assets/lod_levels-light.png">
</picture>

<sub>Level-of-detail comparison across the Pareto front: optimized renders (top), FLIP error maps (middle), and the reference with error and render time per Pareto index (bottom). Render times were measured on an RTX 3060. LOD 0 was re-rendered on an RTX 3070 with the same network weights, because the original render contained artifacts that we attribute to a driver bug in cooperative vector execution. Its image, error map and FLIP value (0.0522, originally 0.0605) come from the re-render; its render time is from the original run.</sub>

<sub>["Jewel Spheres in a Golden Room"](https://www.shadertoy.com/view/7fBSWy) by Onicron, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), function `sceneProbe` approximated by MLPs. The renders are adaptations and keep this license.</sub>

## Contributions

- **An automated pipeline** that parses a shader, collects data for a target
  function with arbitrary signature, fits candidates and evaluates each one in
  the rendered shader.
- **A comparison of three function approximators**: lookup tables (LUT), symbolic
  regression (PySR) and small MLPs, inlined into the fragment shader using
  cooperative vectors.
- **Architecture search per target** with Bayesian optimization, comparing
  single- and multi-objective formulations of render time and image error.
- **Function-space vs. image-space training**, the latter by differentiating
  through the shader with Slang.

## Results

### Three approximators on one target

Each approximator produces a set of candidates, from which the Pareto front of
render time and image error is extracted. The target here ray marches an ocean
height field. All three approximators get faster than the reference, and the MLP
reaches the lowest error.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/approximator_comparison-dark.png">
  <img alt="Renders, FLIP error insets and Pareto fronts of MLP, symbolic regression and lookup table approximations" src="docs/assets/approximator_comparison-light.png">
</picture>

<sub>["Buoy"](https://www.shadertoy.com/view/XdsGDB) by TekF, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (source header: [3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)), function `TraceOcean`. The renders are adaptations and keep this license. Measured on an RTX 3060 at 1280×720.</sub>

### Each approximator has its own domain

Findings on seven Shadertoys:

| Approximator | Works well | Limitation |
|-----------|------------|------------|
| Lookup table | Low-dimensional targets, very low error given enough memory | Degrades sharply beyond four input dimensions |
| Symbolic regression | Cheapest candidates, no host-side changes | Candidates collapse into a narrow band of render times, so it is a poor LOD generator |
| MLP | Spans a wide range of speedup and error, scales to high-dimensional inputs | Most expensive to evaluate, only pays off for costly targets |

### Image-space training helps some shaders and hurts others

Training on the rendered image lowers the error where the target is evaluated
once per pixel (`lt2GRD`). It becomes unstable where the target is evaluated many
times per pixel, such as a ray-marched signed distance function (`Xds3zN`). These
experiments cover two shaders and a single training view, so they are exploratory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/view_driven_comparison-dark.png">
  <img alt="Function-space and image-space training compared on two shaders" src="docs/assets/view_driven_comparison-light.png">
</picture>

<sub>Top: ["Spherical Harmonics lighting"](https://www.shadertoy.com/view/lt2GRD) by jimmikaelkael, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Bottom: ["Raymarching - Primitives"](https://www.shadertoy.com/view/Xds3zN) by Inigo Quilez, MIT. The renders are adaptations and keep these licenses.</sub>

## Requirements

- A GPU and driver with Vulkan cooperative vector support. Results in the thesis
  were measured on an NVIDIA RTX 3060, driver 580.159.03, Fedora Linux 42.
- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/)
- For shader conversion: `glslangValidator`, `spirv-cross` and `slangc` in `PATH`

## Quick start

```bash
uv sync
```

The Shadertoy dataset is not part of this repository, because the shaders belong
to their authors. To run a config, place the `shader.json` of the shader under
`shadertoys/<id>/`, together with any textures it needs under `media/`, then
convert it:

```bash
uv run tools/convert_shadertoy.py --input shadertoys/Xds3zN/shader.json --output slangtoys
uv run main.py --config configs/example_mlp.json --no-wandb
```

Each run writes its dataset, weights, generated shaders and evaluation reports
into a folder under `output/`. Browse and compare runs with
`uv run tools/run_dashboard.py output/`.

## Documentation

- [Pipeline](docs/pipeline.md): config schema, model backends, output layout
- [Converting Shadertoys](docs/convert_shadertoys.md)
- [Tools](docs/tools.md): run dashboard, shader browser, candidate viewer, video rendering
- [Samples](docs/samples.md): small scripts for individual components
- [Profiling](docs/profiling.md) · [Remote storage (B2)](docs/b2-storage.md)
- [Contributing](CONTRIBUTING.md)

## Tests and benchmarks

```bash
uv sync --group dev
uv run pytest
uv run pytest benchmarks/benchmark_mse.py
```

## Citation

```bibtex
@mastersthesis{wuest2026shaderlod,
  author = {W{\"u}st, Dominik},
  title  = {Automatic Shader Function Level of Detail using Neural Networks and Symbolic Regression},
  school = {Karlsruhe Institute of Technology},
  year   = {2026}
}
```

## License and attribution

The project code is MIT licensed, see [LICENSE](LICENSE). Third-party parts are
not covered by it, see [ATTRIBUTION.md](ATTRIBUTION.md).

*This software contains source code provided by NVIDIA Corporation.* It uses code
from NVIDIA's [Falcor](https://github.com/NVIDIAGameWorks/Falcor) and
[RTXNS SDK](https://github.com/NVIDIA-RTX/RTXNS).
