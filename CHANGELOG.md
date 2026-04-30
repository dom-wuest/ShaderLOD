# Changelog

## v0.2.0 (2026-04-30)

### BREAKING CHANGE

- This changes the training pipeline at its core, now we log dataset collection as an individual run and sweeps do not contain any information about dataset collection.

### Feat

- add logging tool
- add comparison for e2e training vs function level
- enhance shader parsing with transitive dependency analysis and visualization
- add function to inline constant static variables in shader code
- add end to end training sample for Xds3zN
- add end-to-end MLP training sample for lt2GRD using Slang autodiff
- add lt2GRD differentiable sample for parameter optimization using Slang autodiff
- animated auto-diff sample
- add Slangtoy Browser for interactive shader viewing
- add shadertoy autodiff example (WIP)
- add dataset visualization notebook for training data analysis
- implement sphere parameter optimization example with autodiff in Slang
- add SDF autodiff example with gradient comparison for sphere and box
- add shader parsing for function extraction and parameter reflection
- collect dataset ahead of training loop
- separate validation set acceptance probability

### Fix

- missing global variable initialization in shadertoy conversion
- remove individual image export from auto-diff sample
- correct auto-diff gradients in Xds3zN optimization sample
- use arrayi instead of vector for MLP input to enable input dim gt. 4
- update path handling to use posix-style paths in AutoDiff examples
- keep HLSL structs and globals in slang-conversion
- strip register bindings
- load individual cubemap faces and copy to cubemap storage

### Refactor

- rename TrainingBuffer to AtomicTrainingSampleBuffer
- move convert_shadertoy.py to tools folder

## v0.1.0 (2026-02-26)

### Feat

- add training sample for slangtoys
- add gpu implementation of MSE
- add parallel reduction shader and host modules
- add shader evaluation script

### Fix

- use correct uniform types to match shadertoy
- update samples to work with latest texture and training buffer bindings
- parallel reduction does not require channel count up front
- tests and samples use float64 to compute numpy sum on CPU
- support for single channel textures in parallel reduction
- disable mipmap
