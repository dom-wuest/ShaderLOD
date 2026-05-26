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

**Copyright**: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.


## NVIDIA Falcor Files

**License**: NVIDIA Falcor License (see [LICENSES/NVIDIA_FALCOR_LICENSE.txt](LICENSES/NVIDIA_FALCOR_LICENSE.txt))

The following files are provided by NVIDIA Corporation and are subject to the NVIDIA Falcor License:
- `src/common/shaders/reduction.cs.slang` 
- `src/flip/shaders/`
  - `ColorHelpers.slang`
  - `flip.hlsli`
  - `FLIPPass.cs.slang`
  - `MathConstants.slang`
  - `ToneMappers.slang`

**Copyright**: Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved. 