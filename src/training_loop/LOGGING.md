# Training Loop Logging Reference

The `train_model(...)` loop logs the following values to the provided `wandb.run`.

Current implementation assumptions:

- Model element type must be `half` (`model.elem_name == "half"`).
- Training/validation `TrainingBuffer` dtype must be `float32` (sample rows are consumed as `float` in shader code).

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
| `train/sample_collection_renders` | int | Number of `renderer.render(...)` calls used to fill the training buffer for the epoch. |
| `train/sample_collection_uniforms` | list[dict] | Uniform dictionaries used for each render call while collecting training samples in that epoch. |
| `validation/loss` | float | Mean validation loss on the fixed validation buffer. |
| `validation/num_samples` | int | Number of validation samples used to compute validation loss. |
| `validation/duration_s` | float | Time spent computing validation loss. |
| `validation/sample_collection_duration_s` | float | Logged at `train/epoch = 0`; time spent collecting the fixed validation dataset. |
| `validation/sample_collection_renders` | int | Logged at `train/epoch = 0`; number of render calls used for validation dataset collection. |
| `validation/sample_collection_uniforms` | list[dict] | Logged at `train/epoch = 0`; uniforms used for each validation collection render call. |

## Run summary (`run.summary`)

| Key | Type | Meaning |
| --- | --- | --- |
| `train/final_loss` | float | Training loss from the last completed epoch. |
| `validation/final_loss` | float | Validation loss from the last completed epoch. |
| `train/epochs_completed` | int | Number of completed epochs. |
| `train/iterations_completed` | int | Number of completed optimizer steps (batches). |
| `train/total_duration_s` | float | Total training-loop wall time in seconds. |
| `finish/reason` | string | Finish code: `max_iter`, `early_stop`, or `NaN`. |
| `validation/sample_collection_duration_s` | float | Time spent collecting the initial validation dataset. |
| `validation/sample_collection_renders` | int | Number of renders used to collect validation samples. |
| `finish/early_stop_detail` | string | Additional detail from the early-stopping criterion (only set when early stopping triggers). |

## Dataset artifact

When `TrainingLoopConfig.log_initial_dataset_artifact=True`, one artifact is logged once before the first optimization batch:

| Artifact | Contents |
| --- | --- |
| `${dataset_artifact_name}-${run.id}` (`type=dataset`) | `samples.npz` with arrays `training_samples` and `validation_samples`. |

Each sample row is packed as `[input_0, ..., input_(fan_in-1), output_0, ..., output_(fan_out-1)]`.
