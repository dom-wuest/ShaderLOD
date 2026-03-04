# Training Loop Logging Reference

The `train_model(...)` loop logs the following values to the provided `wandb.run`.

Current implementation assumptions:

- Model element type must be `half` (`model.elem_name == "half"`).
- Training/validation `AtomicTrainingSampleBuffer` dtype must be `float32` (sample rows are consumed as `float` in shader code).

## Per-epoch metrics (`run.log`)

| Key | Type | Meaning |
| --- | --- | --- |
| `train/epoch` | int | 1-based epoch index. |
| `train/optimizer_step` | int | Last optimizer step index completed in the epoch. |
| `train/loss` | float | Mean training loss on the epoch's collected training buffer. |
| `train/num_samples` | int | Number of training samples used for epoch loss evaluation (`samples_per_epoch`). |
| `train/num_batches` | int | Number of optimization batches executed in the epoch. |
| `train/learning_rate_last` | float | Learning rate used for the last batch in the epoch. |
| `train/epoch_duration_s` | float | End-to-end epoch time in seconds (collection + optimization + validation). |
| `train/sample_collection_duration_s` | float | Time spent rendering training samples into the training buffer. |
| `train/training_duration_s` | float | Time spent running optimization batches only. |
| `train/loss_eval_duration_s` | float | Time spent evaluating training loss on the collected training dataset. |
| `train/sample_collection_renders` | int | Number of `renderer.render(...)` calls used to fill the training buffer for the epoch. |
| `train/sample_collection_uniforms` | list[dict] | Uniform dictionaries used for each render call while collecting training samples in that epoch. |
| `validation/loss` | float | Mean validation loss on the fixed validation buffer. |
| `validation/num_samples` | int | Number of validation samples used to compute validation loss. |
| `validation/duration_s` | float | Time spent computing validation loss. |
| `validation/sample_collection_duration_s` | float | Logged at `train/epoch = 0`; time spent collecting the fixed validation dataset. |
| `validation/sample_collection_renders` | int | Logged at `train/epoch = 0`; number of render calls used for validation dataset collection. |
| `validation/sample_collection_uniforms` | list[dict] | Logged at `train/epoch = 0`; uniforms used for each validation collection render call. |
| `train/config/training_buffer_acceptance_probability` | float | Logged at `train/epoch = 0`; acceptance probability used for training-buffer sample collection. |
| `train/config/validation_buffer_acceptance_probability` | float | Logged at `train/epoch = 0`; acceptance probability used for validation-buffer sample collection. |

## Run summary (`run.summary`)

| Key | Type | Meaning |
| --- | --- | --- |
| `train/final_loss` | float | Training loss from the last completed epoch. |
| `validation/final_loss` | float | Validation loss from the last completed epoch. |
| `train/epochs_completed` | int | Number of completed epochs. |
| `train/iterations_completed` | int | Number of completed optimizer steps (batches). |
| `train/total_duration_s` | float | Total training-loop wall time in seconds. |
| `finish/reason` | string | Finish code: `max_iter`, `early_stop`, or `NaN`. |
| `train/config/training_buffer_acceptance_probability` | float | Effective acceptance probability used for the training buffer. |
| `train/config/validation_buffer_acceptance_probability` | float | Effective acceptance probability used for the validation buffer (`TrainingLoopConfig.validation_buffer_acceptance_probability` or training probability fallback). |
| `validation/sample_collection_duration_s` | float | Time spent collecting the initial validation dataset. |
| `validation/sample_collection_renders` | int | Number of renders used to collect validation samples. |
| `finish/early_stop_detail` | string | Additional detail from the early-stopping criterion (only set when early stopping triggers). |

## Dataset artifact

When `TrainingLoopConfig.log_initial_dataset_artifact=True`, one artifact is logged once before the first optimization batch:

| Artifact | Contents |
| --- | --- |
| `${dataset_artifact_name}-${run.id}` (`type=dataset`) | `samples.npz` with arrays `training_samples` and `validation_samples`. |

Each sample row is packed as `[input_0, ..., input_(fan_in-1), output_0, ..., output_(fan_out-1)]`.

## Evaluation metrics (`evaluate_renderer_pair`)

The evaluation loop logs one entry per frame under `eval/*` and summary values under `run.summary`.

### Per-frame metrics (`run.log`)

| Key | Type | Meaning |
| --- | --- | --- |
| `eval/frame` | int | 1-based frame index. |
| `eval/metric_name` | string | Metric identifier (for example `mse`). |
| `eval/error` | float | Scalar metric value for the current reference/inference frame pair. |
| `eval/reference/render_time_ms` | float | Preferred render timing for reference renderer (GPU timing if available, else wall-clock). |
| `eval/inference/render_time_ms` | float | Preferred render timing for inference renderer (GPU timing if available, else wall-clock). |
| `eval/reference/render_wall_time_ms` | float | Wall-clock render time for the reference renderer. |
| `eval/inference/render_wall_time_ms` | float | Wall-clock render time for the inference renderer. |
| `eval/reference/render_gpu_time_ms` | float | GPU timestamp duration for reference render (when available). |
| `eval/inference/render_gpu_time_ms` | float | GPU timestamp duration for inference render (when available). |
| `eval/speedup_ratio` | float | `reference_render_time_ms / inference_render_time_ms` for the frame. |
| `eval/uniforms` | dict | Uniforms used for the frame render pair. |

### Run summary (`run.summary`)

| Key | Type | Meaning |
| --- | --- | --- |
| `eval/metric_name` | string | Metric identifier used for the run. |
| `eval/num_frames` | int | Number of evaluated frame pairs. |
| `eval/error_mean` | float | Mean frame-wise error. |
| `eval/error_std` | float | Standard deviation of frame-wise error. |
| `eval/error_min` | float | Minimum frame-wise error. |
| `eval/error_max` | float | Maximum frame-wise error. |
| `eval/reference/render_time_ms_mean` | float | Mean preferred render time for reference renderer. |
| `eval/inference/render_time_ms_mean` | float | Mean preferred render time for inference renderer. |
| `eval/reference/render_wall_time_ms_mean` | float | Mean reference wall-clock render time. |
| `eval/inference/render_wall_time_ms_mean` | float | Mean inference wall-clock render time. |
| `eval/reference/render_gpu_time_ms_mean` | float | Mean reference GPU render time (when available). |
| `eval/inference/render_gpu_time_ms_mean` | float | Mean inference GPU render time (when available). |
| `eval/speedup_ratio_mean` | float | Mean `reference_render_time_ms / inference_render_time_ms`. |
| `eval/total_duration_s` | float | End-to-end evaluation duration in seconds. |
