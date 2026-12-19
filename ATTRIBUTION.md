# Third-Party Attribution and Licensing

This project contains code and materials from multiple sources, each governed by their respective licenses.

## Project Code

**License**: MIT License (see [LICENSE](LICENSE))

All original code written for this project is licensed under the MIT License, unless otherwise noted in individual files.

## NVIDIA RTX SDK Files

**License**: NVIDIA RTX SDKs License (see [LICENSES/NVIDIA_RTX_SDK_LICENSE.txt](LICENSES/NVIDIA_RTX_SDK_LICENSE.txt))

The following files are provided by NVIDIA Corporation and are subject to the NVIDIA RTX SDKs License:

### Core Implementation
- `src/rtxns/NeuralModules.py` - Neural module implementations

### Shader Libraries (in `src/rtxns/shaders/`)
- `Activation.slang`
- `CooperativeVectorAutoDiff.slang`
- `CooperativeVectorDerivatives.slang`
- `CooperativeVectorFunctions.slang`
- `LinearOps.slang`
- `Loss.slang`
- `MLP.slang`
- `NeuralModules.slang`
- `Optimizers.slang`
- `PCG32.slang`
- `Utils.slang`

### Sample Code
- `samples/SlangpyTraining/SlangpyTraining.py`
- `samples/SlangpyTraining/SlangpyTraining.slang`
- `samples/SlangpyTraining/nvidia-logo.png`

### Adapted from the RTXNS Samples
The following files are modifications of NVIDIA RTXNS sample code. As required by the license:
"This software contains source code provided by NVIDIA Corporation."
- `src/training_loop/shaders/training.slang`
- `samples/SlangpyInference/SlangpyInference.py`
- `samples/SlangpyInference/SlangpyInference.slang`
- `samples/WandB/HyperParamTuning.py`
- `samples/WandB/training.slang`
- `experiments/ContextReuseBenchmark/ContextReuseBenchmark.py`
- `experiments/ContextReuseBenchmark/context_reuse_training.slang`

**Copyright**: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.


## NVIDIA Falcor Files

**License**: NVIDIA Falcor License (see [LICENSES/NVIDIA_FALCOR_LICENSE.txt](LICENSES/NVIDIA_FALCOR_LICENSE.txt))

The following files are provided by NVIDIA Corporation and are subject to the NVIDIA Falcor License:
- `src/common/shaders/reduction.cs.slang` 
- `src/flip/shaders/`
  - `ColorHelpers.slang`
  - `flip.hlsli`
  - `FLIPPass.cs.slang`
  - `MathConstants.slangh`
  - `ToneMappers.slang`

**Copyright**: Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.


## Shadertoy Shaders

Some samples contain shaders from [Shadertoy](https://www.shadertoy.com), converted
from GLSL to Slang and modified. Each file carries a header naming the original
author, source and license.

### "Raymarching - Primitives" by Inigo Quilez ([Xds3zN](https://www.shadertoy.com/view/Xds3zN))

**License**: MIT License, Copyright © 2013 Inigo Quilez (full text in each file header)

- `samples/AutoDiff/Xds3zN_differentiable.slang`
- `samples/AutoDiff/Xds3zN_optimize.slang`
- `samples/AutoDiff/Xds3zN_e2e.slang` (the section between `SHADERTOY BEGIN` and `SHADERTOY END`)

### "Spherical Harmonics lighting" by jimmikaelkael ([lt2GRD](https://www.shadertoy.com/view/lt2GRD))

**License**: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

These files are adaptations of the original shader and are therefore licensed
under CC BY-NC-SA 4.0 as a whole, **not** under this project's MIT License:

- `samples/AutoDiff/lt2GRD_differentiable.slang`
- `samples/AutoDiff/lt2GRD_e2e.slang`

### README figures and video (`docs/assets/`)

The renders and error maps in these files are adaptations of the shaders below
and keep their licenses, **not** this project's MIT License:

- `lod_levels-*.png`, `lod_still_split_metrics.png`, `lod_thumbnail.mp4`: "Jewel Spheres in a Golden Room" by Onicron ([7fBSWy](https://www.shadertoy.com/view/7fBSWy)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- `approximator_comparison-*.png`: "Buoy" by TekF ([XdsGDB](https://www.shadertoy.com/view/XdsGDB)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (source header: [3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/))
- `view_driven_comparison-*.png`: "Spherical Harmonics lighting" by jimmikaelkael ([lt2GRD](https://www.shadertoy.com/view/lt2GRD)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and "Raymarching - Primitives" by Inigo Quilez ([Xds3zN](https://www.shadertoy.com/view/Xds3zN)), MIT License, Copyright © 2013 Inigo Quilez

### Shader Dataset

The Shadertoy dataset used for the experiments (`shadertoys/`, `slangtoys/`,
`media/`) is not part of this repository. The configs only reference shaders by
their Shadertoy ID.