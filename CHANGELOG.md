# Changelog

## v0.4.0 (2026-06-25)

### BREAKING CHANGE

- The config now takes speedup_min, error_max and score_min constraints and resturns status succeeded, constraint_violated or error.
- The config structure has been modified significantly by separating `model`, `hpo` and `logging`, also added typed parameters to support Ax.
- Changed error metric terminology from "MSE" to a more generic "error" across pipeline and the dashboard.

### Feat

- add dataset size configuration files for varying sizes (1M, 10M, 100M) to evaluate MLP training
- add evaluate_candidate script for re-evaluating trained candidates
- add view-driven vs. function-level MLP comparison scripts and configurations
- add option to disable MLP early stopping
- add multi-run comparison video rendering functionality WIP
- implement comparison image labeling and export functionality
- add non-finite cell diagnostics in LUT
- add max LUT upload size configuration and handling in B2 sync
- select trials from pareto plot in run inspector
- enhance multi-run comparison with per-run trial selection and error metrics
- add PySR statistics tracking and overview in dashboard
- add PySR profiling and duration tracking
- Implement PySR backend and inference shader generation
- add symbolic regression example and update dependencies
- enhance Pareto visualization in dashboards to highlight pareto-optimal trials
- add duration axis unit handling and improve duration breakdown figures in dashboard
- add CPU profiling utility to track performance during trial generation, MLP training and evaluation
- add constraint visualization, highlight pareto-optimal trials and makr constraint violations in dashboard
- add GPU profiling utility and integrate into training and evaluation pipeline
- add buffer reduction in ParallelReducer
- add Ax optimizer for MOBO as alternative to WandB sweeps
- add Ax dependency and MOBO samples
- add FLIP visualization in dashboard and refactor error metric handling
- add FLIP implementations for CPU and GPU
- add support for EXR image format in framebuffer saving and loading
- introduce experiment management and parent configs
- add video rendering functionality to dashboard
- update training batch handling to include epoch indices and batch offset
- add compare view for run analysis
- add Additive objective class with customizable weighting
- add new objective 'speedup_only' and update Pareto figure visualization
- replace old TextureLUT in pipeline with new buffer-based LUT
- add buffer-based LUT implementation and sample
- implement new objective system with neg_mse and refactor efficiency calculations
- add download tool for shadertoys
- add objective score visualization in dashboard
- add support for 6D LUTs with corresponding shader and buffer updates
- extended visualization dashboard with pareto plot, better layout, perf stats

### Fix

- fix mipmap sampling methods for 2D textures and Cubemaps
- filtering for invalid rows (NaN, Inf) in dataset preparation
- handle optimization completion in Ax backend and log appropriate messages
- use correct trial names for Ax runs in video generation and add flip error to video options
- exclude constraint-violated trials from best-so-far line calculation
- minor bugfixes on run data loading to support PySR trials and update dashboard for PySR backend
- update feasibility checks for outcome constraints in demo scripts
- add W&B trial directory mapping for data loading on fixed or Ax runs
- update sweep metric name for objective scoring
- add missing objective functions configuration and improve pipeline error handling
- adapt visualization for new HPO logs and config options
- correct constant k in objective equation
- export trial hparams.json if LUT trial execution fails
- select best trial based on objective score in LUT and MLP stages and log the score for analysis
- store correct wandb run id in dataset stats.json

### Refactor

- move shadertoy_browser to tools
- split monolithic visualization dashboard into modules and reusable plotting and loading components
- change constraint handling from regex to predefined error, speedup and score constraints and updated example configs

### Perf

- use GPU loss tracking and reductione in training loop to reduce CPU load and memory transfer of loss buffer
- removed vector copy from rtxns::EncodeFrequencyN function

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
