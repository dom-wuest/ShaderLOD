# Changelog

## v0.3.0 (2026-05-15)

### BREAKING CHANGE

- Removed the model_initializer_autogen.h, evaluation generates a copy per trial now.
- remove `error_mean` from all logs, replaced by explicit `mse_mean`.
- separate perf/ and correctness/ logs instead of eval/.
- Remove random sampling during evaluation, invalidate 'evaluation/num_frames' and 'evaluation/time_interval'.

### Feat

- add ShaderSyncOrchestrator for managing shader asset uploads to Backblaze B2
- add Backblaze B2 sync orchestrator for pipeline run artifacts
- add efficiency scores as optimization objectives.
- add run browser to view and organize runs and suites
- add surrogate loader and video renderer to replay the evaluation video
- add function to persist evaluation trajectory samples for replay
- implement LUT backend with configuration and evaluation support
- add LUT implementation and tests
- add LUT example
- include target function in run folder name
- support multiple target functions in pipeline configuration
- support running multiple JSON config files sequentially in the pipeline
- add shuffle_training_samples parameter to model defaults and update related configurations
- add fixed-parameter run support in MLP stage and update pipeline documentation
- add interactive dashboard for hyperparameter trials
- separate correctness and performance evaluation
- fixed trajectories for evaluation stage
- add warmup_frames parameter to evaluation configuration and logic
- add tooling for generating differentiable shadertoys
- Implement pipeline structure with MLP surrogate backend

### Fix

- run ID parsing and sync functionality for remote suite manifests to correctly show remote runs in dashboard
- generate per-trial inference shader to bypass slangpy caching
- ensure LOSS_EPSILON is correctly typed in RTXNS loss function calculations
- multiprocess suite orchestration for isolated GPU context
- support dim>4 in frequency encoding by using array
- skip sound passes in shader conversion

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
