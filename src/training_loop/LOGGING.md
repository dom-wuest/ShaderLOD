# Training Loop Logging Reference

The dataset + training pipeline is split into two stages:

1. `collect_dataset(...)` logs `dataset/*` metrics for one-time sample collection/splitting.
2. `train_model(...)` logs `train/*` and `validation/*` metrics for optimization/evaluation.

Current implementation assumptions:

- Model element type must be `half` (`model.elem_name == "half"`).
- Dataset buffers consumed by `train_model(...)` must be `float32`.

## Dataset collection metrics (`collect_dataset`, `run.log`)

### Per-frame collection metrics

| Key | Type | Meaning |
| --- | --- | --- |
| `dataset/collection/frame` | int | 1-based frame number during collection. |
| `dataset/collection/render_index` | int | 0-based render index passed to the sampling strategy. |
| `dataset/collection/samples_collected_this_frame` | int | Number of newly appended samples from this render call. |
| `dataset/collection/samples_collected_total` | int | Running total collected samples after this frame. |
| `dataset/collection/uniforms` | dict | Uniforms used for this frame's render call. |

### Collection summary metrics

| Key | Type | Meaning |
| --- | --- | --- |
| `dataset/collection/frames_rendered` | int | Number of render calls used to collect the full dataset. |
| `dataset/collection/total_duration_s` | float | End-to-end collection duration in seconds. |
| `dataset/collection/target_total_samples` | int | Requested `train_samples + validation_samples`. |
| `dataset/collection/uniforms_used` | list[dict] | Uniforms used for all collection render calls. |
| `dataset/collection/samples_per_frame` | list[int] | Per-frame collected sample counts. |
| `dataset/train/num_samples` | int | Number of training samples in the final split. |
| `dataset/validation/num_samples` | int | Number of validation samples in the final split. |
| `dataset/train/sample_dim_min` | list[float] | Per-dimension minimum over training samples. |
| `dataset/train/sample_dim_mean` | list[float] | Per-dimension mean over training samples. |
| `dataset/train/sample_dim_max` | list[float] | Per-dimension maximum over training samples. |
| `dataset/validation/sample_dim_min` | list[float] | Per-dimension minimum over validation samples. |
| `dataset/validation/sample_dim_mean` | list[float] | Per-dimension mean over validation samples. |
| `dataset/validation/sample_dim_max` | list[float] | Per-dimension maximum over validation samples. |

The same collection summary keys are also written to `run.summary`.

## Training metrics (`train_model`, `run.log`)

| Key | Type | Meaning |
| --- | --- | --- |
| `train/epoch` | int | 1-based epoch index. |
| `train/optimizer_step` | int | Last optimizer step completed in the epoch. |
| `train/loss` | float | Mean training loss over the full training dataset. |
| `train/num_samples` | int | Number of training samples used for train-loss evaluation. |
| `train/num_batches` | int | Number of optimization batches executed in the epoch. |
| `train/learning_rate_last` | float | Learning rate used by the last batch in the epoch. |
| `train/epoch_duration_s` | float | End-to-end epoch duration in seconds. |
| `train/training_duration_s` | float | Time spent in optimization batches only. |
| `train/loss_eval_duration_s` | float | Time spent evaluating training loss. |
| `validation/loss` | float | Mean validation loss over the full validation dataset. |
| `validation/num_samples` | int | Number of validation samples used for validation loss. |
| `validation/duration_s` | float | Time spent evaluating validation loss. |

## Training summary (`train_model`, `run.summary`)

| Key | Type | Meaning |
| --- | --- | --- |
| `train/final_loss` | float | Training loss from the last completed epoch. |
| `validation/final_loss` | float | Validation loss from the last completed epoch. |
| `train/epochs_completed` | int | Number of completed epochs. |
| `train/iterations_completed` | int | Number of completed optimizer steps. |
| `train/total_duration_s` | float | Total optimization-loop duration in seconds. |
| `finish/reason` | string | Finish code: `max_iter`, `early_stop`, or `NaN`. |
| `finish/early_stop_detail` | string | Additional early-stop detail (when early stopping triggers). |
| `dataset/train/num_samples` | int | Training sample count used by the dataset provider. |
| `dataset/validation/num_samples` | int | Validation sample count used by the dataset provider. |

## Dataset artifact (`collect_dataset`)

When `DatasetCollectionConfig.log_dataset_artifact=True`, one artifact is logged:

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
| `eval/metric_name` | string | Metric identifier used for the run (`mse_gpu`, `mse_cpu`, `rmse_gpu`, `rmse_cpu`, `mrse_gpu`, `mrse_cpu`, `flip_gpu`, `flip_cpu`). |
| `eval/num_frames` | int | Number of evaluated frame pairs. |
| `eval/error_mean` | float | Mean frame-wise error scalar (MSE or FLIP, see `metric_name`). |
| `eval/error_std` | float | Standard deviation of frame-wise error. |
| `eval/error_min` | float | Minimum frame-wise error. |
| `eval/error_max` | float | Maximum frame-wise error. |
| `eval/psnr` | float | PSNR derived from `error_mean` (log₁₀-based). Only emitted when `metric_name` starts with `mse`. |
| `eval/log_mse` | float | log₁₀(`error_mean`). Only emitted when `metric_name` starts with `mse`. |
| `eval/efficiency/<name>` | float | Efficiency score when `objective.name != "neg_error"`. |
| `eval/reference/render_time_ms_mean` | float | Mean preferred render time for reference renderer. |
| `eval/inference/render_time_ms_mean` | float | Mean preferred render time for inference renderer. |
| `eval/reference/render_wall_time_ms_mean` | float | Mean reference wall-clock render time. |
| `eval/inference/render_wall_time_ms_mean` | float | Mean inference wall-clock render time. |
| `eval/reference/render_gpu_time_ms_mean` | float | Mean reference GPU render time (when available). |
| `eval/inference/render_gpu_time_ms_mean` | float | Mean inference GPU render time (when available). |
| `eval/speedup_ratio_mean` | float | Mean `reference_render_time_ms / inference_render_time_ms`. |
| `eval/total_duration_s` | float | End-to-end evaluation duration in seconds. |
