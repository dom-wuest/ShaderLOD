from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, cast

import numpy as np
import slangpy as spy
import wandb
from slangpy.experimental.gridarg import grid

from common import ParallelReducer
from common.CpuProfiler import CpuProfiler, ProfileLevel
from common.GpuProfiler import (
    COLOR_EVAL,
    COLOR_TRAIN,
    GpuProfiler,
    aggregate_region_means,
)
from rtxns.NeuralModules import CoopVecModule
from training_buffer.TrainingSampleBuffer import TrainingSampleBuffer
from training_loop.batch_provider import DatasetBatchProvider

TRAINING_LOOP_SHADER_PATH = Path(__file__).parent / "shaders" / "training.slang"


class LearningRateScheduler(Protocol):
    def get_learning_rate(self, optimizer_step: int) -> float:
        """Return the learning rate for the given 1-based optimizer step."""
        raise NotImplementedError(
            "LearningRateScheduler must implement get_learning_rate(...)"
        )


class EarlyStoppingCriterion(Protocol):
    def should_stop(
        self,
        *,
        epoch: int,
        optimizer_step: int,
        train_loss: float,
        validation_loss: float,
    ) -> "EarlyStoppingDecision":
        """Decide whether training should stop at the end of the current epoch."""
        raise NotImplementedError(
            "EarlyStoppingCriterion must implement should_stop(...)"
        )


@dataclass
class ConstantLearningRateScheduler:
    learning_rate: float

    def get_learning_rate(self, optimizer_step: int) -> float:
        return float(self.learning_rate)


@dataclass
class EarlyStoppingDecision:
    stop: bool
    reason: str = ""


@dataclass
class NoEarlyStopping:
    def should_stop(
        self,
        *,
        epoch: int,
        optimizer_step: int,
        train_loss: float,
        validation_loss: float,
    ) -> EarlyStoppingDecision:
        return EarlyStoppingDecision(False, "")


@dataclass
class PatienceEarlyStopping:
    patience: int
    min_delta: float = 0.0
    best_validation_loss: float = field(default=float("inf"), init=False)
    bad_epochs: int = field(default=0, init=False)

    def should_stop(
        self,
        *,
        epoch: int,
        optimizer_step: int,
        train_loss: float,
        validation_loss: float,
    ) -> EarlyStoppingDecision:
        if validation_loss + self.min_delta < self.best_validation_loss:
            self.best_validation_loss = validation_loss
            self.bad_epochs = 0
            return EarlyStoppingDecision(False, "")

        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            return EarlyStoppingDecision(
                True,
                (
                    "validation loss did not improve by at least "
                    f"{self.min_delta} for {self.patience} epoch(s)"
                ),
            )

        return EarlyStoppingDecision(False, "")


@dataclass
class TrainingLoopConfig:
    batch_size: int
    max_iterations: int
    grad_scale: float = 128.0
    shuffle_training_samples: bool = True
    random_seed: int = 12345


@dataclass
class TrainingLoopResult:
    finish_reason: str
    epochs_completed: int
    iterations_completed: int
    final_train_loss: float
    final_validation_loss: float
    total_duration_s: float
    history: list[dict[str, Any]]


@dataclass
class _OptimizerState:
    moments1: spy.NDBuffer
    moments2: spy.NDBuffer
    param_float: spy.NDBuffer
    parameter: spy.NDBuffer
    gradient: spy.NDBuffer
    num_params: int


def _resolve_learning_rate(
    scheduler: LearningRateScheduler | Callable[[int], float], optimizer_step: int
) -> float:
    if hasattr(scheduler, "get_learning_rate"):
        return float(scheduler.get_learning_rate(optimizer_step))
    if callable(scheduler):
        scheduler_fn = cast(Callable[[int], float], scheduler)
        return float(scheduler_fn(optimizer_step))
    raise TypeError(
        "learning_rate_scheduler must define get_learning_rate(...) or be callable"
    )


def _resolve_early_stopping(
    criteria: EarlyStoppingCriterion | Callable[..., Any],
    *,
    epoch: int,
    optimizer_step: int,
    train_loss: float,
    validation_loss: float,
) -> EarlyStoppingDecision:
    if hasattr(criteria, "should_stop"):
        result = criteria.should_stop(
            epoch=epoch,
            optimizer_step=optimizer_step,
            train_loss=train_loss,
            validation_loss=validation_loss,
        )
    else:
        if not callable(criteria):
            raise TypeError(
                "Early stopping criteria must define should_stop(...) or be callable."
            )
        criteria_fn = cast(Callable[..., Any], criteria)
        result = criteria_fn(
            epoch=epoch,
            optimizer_step=optimizer_step,
            train_loss=train_loss,
            validation_loss=validation_loss,
        )

    if isinstance(result, EarlyStoppingDecision):
        return result

    if isinstance(result, tuple):
        if len(result) == 0:
            return EarlyStoppingDecision(False, "")
        stop = bool(result[0])
        reason = "" if len(result) < 2 else str(result[1])
        return EarlyStoppingDecision(stop, reason)

    return EarlyStoppingDecision(bool(result), "")


def _evaluate_dataset_loss(
    *,
    device: spy.Device,
    eval_dataset_loss_fn: Any,
    model: CoopVecModule,
    dataset: TrainingSampleBuffer,
    sample_count: int,
    sample_loss_buffer: spy.NDBuffer,
    reducer: ParallelReducer,
    profiler: GpuProfiler,
    region_name: str = "validation_eval",
) -> float:
    cmd = device.create_command_encoder()
    with profiler.region(cmd, region_name, color=COLOR_EVAL):
        eval_dataset_loss_fn.append_to(
            cmd,
            model,
            dataset,
            sample_loss_buffer,
            sampleIndex=grid((sample_count,)),
        )
    device.submit_command_buffer(cmd.finish())

    loss_sum = float(
        reducer.reduce_buffer_sum(sample_loss_buffer, count=sample_count)[0]
    )
    return loss_sum / sample_count


def train_model(
    *,
    model: CoopVecModule,
    device: spy.Device,
    run: wandb.Run,
    batch_provider: DatasetBatchProvider,
    learning_rate_scheduler: LearningRateScheduler | Callable[[int], float],
    early_stopping_criteria: EarlyStoppingCriterion | Callable[..., Any],
    loss_name: str,
    config: TrainingLoopConfig,
    profiler: GpuProfiler,
    cpu_profiler: CpuProfiler | None = None,
    profile_log_per_epoch: bool = True,
    on_epoch_end: Callable[[int], None] | None = None,
) -> TrainingLoopResult:
    """Train a `CoopVecModule` from pre-collected dataset buffers.

    Dataset access is delegated to `batch_provider`, which supplies per-batch
    index buffers and fixed train/validation datasets.
    """
    # Normalize the CPU profiler once here so every call site below can use it
    # unconditionally — a disabled profiler is a real, near-free object.
    if cpu_profiler is None:
        cpu_profiler = CpuProfiler()

    if config.batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if config.max_iterations <= 0:
        raise ValueError("max_iterations must be > 0")
    if config.grad_scale <= 0.0:
        raise ValueError("grad_scale must be > 0")

    loss_name = loss_name.strip()
    if not loss_name:
        raise ValueError("loss_name must be a non-empty Slang loss type name")

    training_sample_count = int(batch_provider.training_sample_count)
    validation_sample_count = int(batch_provider.validation_sample_count)
    train_eval_dataset, train_eval_count = batch_provider.get_training_eval_dataset()
    validation_eval_dataset, validation_eval_count = (
        batch_provider.get_validation_eval_dataset()
    )
    if train_eval_count != training_sample_count:
        raise ValueError(
            "batch_provider.get_training_eval_dataset count mismatch with "
            f"training_sample_count: {train_eval_count} != {training_sample_count}"
        )
    if validation_eval_count != validation_sample_count:
        raise ValueError(
            "batch_provider.get_validation_eval_dataset count mismatch with "
            f"validation_sample_count: {validation_eval_count} != {validation_sample_count}"
        )
    if training_sample_count <= 0:
        raise ValueError("training dataset must contain at least one sample")
    if validation_sample_count <= 0:
        raise ValueError("validation dataset must contain at least one sample")

    if train_eval_dataset.dtype != spy.DataType.float32:
        raise ValueError(
            "train_model currently expects float32 training datasets because "
            "training samples are consumed as float values in the shader."
        )
    if validation_eval_dataset.dtype != spy.DataType.float32:
        raise ValueError(
            "train_model currently expects float32 validation datasets because "
            "training samples are consumed as float values in the shader."
        )

    expected_elem_size = int(model.fan_in + model.fan_out)
    if train_eval_dataset.elem_size != expected_elem_size:
        raise ValueError(
            "training dataset elem_size mismatch: "
            f"expected {expected_elem_size}, got {train_eval_dataset.elem_size}"
        )
    if validation_eval_dataset.elem_size != expected_elem_size:
        raise ValueError(
            "validation dataset elem_size mismatch: "
            f"expected {expected_elem_size}, got {validation_eval_dataset.elem_size}"
        )

    if model.elem_name != "half":
        raise ValueError(
            "train_model currently supports half-precision CoopVec models only "
            f"(got '{model.elem_name}')."
        )

    if len(model.parameters()) == 0:
        raise ValueError("Model has no trainable parameters")
    if len(model.parameters()) != len(model.gradients()):
        raise ValueError("Model parameters() and gradients() sizes do not match")

    try:
        # IMPORTANT: in Slangpy 0.38.1, loading from file requires posix paths even on Windows
        training_module = spy.Module.load_from_file(
            device, TRAINING_LOOP_SHADER_PATH.as_posix()
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load training shader module. Ensure device include paths contain "
            "rtxns and training_buffer shader directories."
        ) from exc

    train_batch_fn = training_module[
        f"TrainBatch<{model.fan_in}, {model.fan_out}, {model.type_name}, {loss_name}>"
    ]
    eval_dataset_loss_fn = training_module[
        f"EvalDatasetLoss<{model.fan_in}, {model.fan_out}, {model.type_name}, {loss_name}>"
    ]
    optimizer_step_fn = training_module.OptimizerStep

    optimizer_states: list[_OptimizerState] = []
    for parameter, gradient in zip(model.parameters(), model.gradients()):
        param_float = training_module.ConvertToFloat(parameter)
        shape = parameter.shape
        num_params = int(np.prod(shape.as_list()))
        optimizer_states.append(
            _OptimizerState(
                moments1=spy.NDBuffer.zeros_like(param_float),
                moments2=spy.NDBuffer.zeros_like(param_float),
                param_float=param_float,
                parameter=parameter,
                gradient=gradient,
                num_params=num_params,
            )
        )

    # The batch provider wrap-pads the final batch up to batch_size, so the
    # per-epoch loss buffer must hold one slot per scheduled sample slot, not
    # per unique training sample.
    num_batches_per_epoch = math.ceil(training_sample_count / config.batch_size)
    train_sample_loss_buffer = spy.NDBuffer(
        device, "float", shape=(num_batches_per_epoch * config.batch_size,)
    )
    validation_sample_loss_buffer = spy.NDBuffer(
        device, "float", shape=(validation_sample_count,)
    )
    reducer = ParallelReducer(device, profiler=profiler)

    rng = np.random.default_rng(seed=config.random_seed)
    loss_scale = config.grad_scale / config.batch_size

    run.define_metric("train/epoch")
    run.define_metric("train/*", step_metric="train/epoch")
    run.define_metric("validation/*", step_metric="train/epoch")
    run.define_metric("cpu_profile/*", step_metric="train/epoch")

    run.summary["dataset/train/num_samples"] = int(training_sample_count)
    run.summary["dataset/validation/num_samples"] = int(validation_sample_count)

    optimizer_step = 1
    epoch = 0
    finish_reason = "max_iter"
    early_stop_detail = ""
    history: list[dict[str, Any]] = []
    final_train_loss = float("nan")
    final_validation_loss = float("nan")

    total_start = time.time()

    while optimizer_step <= config.max_iterations:
        epoch += 1
        epoch_start = time.time()

        with cpu_profiler.region("permutation", level=ProfileLevel.FINE):
            batch_provider.begin_epoch(
                epoch=epoch,
                shuffle=config.shuffle_training_samples,
                rng=rng,
                batch_size=config.batch_size,
            )

        train_start = time.time()
        batches_run = 0
        samples_written_this_epoch = 0
        last_learning_rate = 0.0

        cmd = device.create_command_encoder()
        with (
            cpu_profiler.region("record_cmd", level=ProfileLevel.FINE),
            profiler.region(cmd, f"epoch_{epoch}", color=COLOR_TRAIN),
        ):
            for batch_idx in range(num_batches_per_epoch):
                if optimizer_step > config.max_iterations:
                    break

                train_dataset, epoch_index_buffer, batch_offset, batch_count = (
                    batch_provider.get_training_batch(
                        batch_index=batch_idx,
                        batch_size=config.batch_size,
                    )
                )

                learning_rate = _resolve_learning_rate(
                    learning_rate_scheduler, optimizer_step
                )
                last_learning_rate = learning_rate

                with profiler.region(cmd, "train_step", color=COLOR_TRAIN):
                    train_batch_fn.append_to(
                        cmd,
                        model,
                        train_dataset,
                        epoch_index_buffer,
                        train_sample_loss_buffer,
                        batchOffset=batch_offset,
                        lossScale=loss_scale,
                        sampleSlot=grid((batch_count,)),
                    )

                    for state in optimizer_states:
                        optimizer_step_fn.append_to(
                            cmd,
                            moments1=state.moments1,
                            moments2=state.moments2,
                            paramF=state.param_float,
                            paramT=state.parameter,
                            grad=state.gradient,
                            learningRate=learning_rate,
                            gradScale=config.grad_scale,
                            iteration=optimizer_step,
                            idx=grid((state.num_params,)),
                        )

                optimizer_step += 1
                batches_run += 1
                samples_written_this_epoch += int(batch_count)

        with cpu_profiler.region("train_dispatch", level=ProfileLevel.FINE):
            device.submit_command_buffer(cmd.finish())

            train_loss_sum = float(
                reducer.reduce_buffer_sum(
                    train_sample_loss_buffer, count=samples_written_this_epoch
                )[0]
            )
            train_loss = train_loss_sum / samples_written_this_epoch
        train_duration_s = time.time() - train_start

        validation_start = time.time()
        with cpu_profiler.region("validation", level=ProfileLevel.FINE):
            validation_eval_dataset, validation_eval_count = (
                batch_provider.get_validation_eval_dataset()
            )
            validation_loss = _evaluate_dataset_loss(
                device=device,
                eval_dataset_loss_fn=eval_dataset_loss_fn,
                model=model,
                dataset=validation_eval_dataset,
                sample_count=validation_eval_count,
                sample_loss_buffer=validation_sample_loss_buffer,
                reducer=reducer,
                profiler=profiler,
            )
        validation_duration_s = time.time() - validation_start

        epoch_duration_s = time.time() - epoch_start
        final_train_loss = train_loss
        final_validation_loss = validation_loss

        # Drain the profiler at the natural epoch boundary. With timestamps
        # disabled this is a no-op; with them enabled it issues a single
        # CPU/GPU sync to read back every region recorded above (train_step,
        # reduction_*, validation_eval) and aggregate them for W&B.
        epoch_profile_summary: dict[str, float] = {}
        with cpu_profiler.region("aggregate_region_means", level=ProfileLevel.FINE):
            epoch_trees = profiler.collect()
            if profile_log_per_epoch and epoch_trees:
                stats = aggregate_region_means([epoch_trees])
                for qualified, vals in stats.items():
                    epoch_profile_summary[f"profile/{qualified}/mean_ms"] = vals[
                        "mean_ms"
                    ]
                    epoch_profile_summary[f"profile/{qualified}/min_ms"] = vals[
                        "min_ms"
                    ]
                    epoch_profile_summary[f"profile/{qualified}/max_ms"] = vals[
                        "max_ms"
                    ]

        epoch_log = {
            "train/epoch": epoch,
            "train/optimizer_step": optimizer_step - 1,
            "train/loss": train_loss,
            "train/num_samples": int(training_sample_count),
            "train/num_batches": batches_run,
            "train/learning_rate_last": last_learning_rate,
            "train/epoch_duration_s": epoch_duration_s,
            "train/training_duration_s": train_duration_s,
            "validation/loss": validation_loss,
            "validation/num_samples": int(validation_sample_count),
            "validation/duration_s": validation_duration_s,
        }
        epoch_log.update(epoch_profile_summary)
        with cpu_profiler.region("wandb_log", level=ProfileLevel.FINE):
            run.log(epoch_log)
        history.append(epoch_log)

        # Optional per-epoch hook (e.g. weight checkpointing). When None this is
        # a single truthiness check — no GPU readback and no I/O. The callback
        # decides for itself whether the current epoch is a checkpoint epoch.
        if on_epoch_end is not None:
            with cpu_profiler.region("checkpoint", level=ProfileLevel.COARSE):
                on_epoch_end(epoch)

        # Drain the CPU profiler and log it in a SEPARATE W&B call so CPU timing
        # never mixes into the training-metrics row. Regions recorded after this
        # drain ("profile_log" — which measures this very call — and
        # "early_stopping" below) land in the *next* epoch's row; all regions are
        # still summed exactly into the end-of-training totals written to the run
        # summary, which is what the dashboard breakdown reads.
        cpu_trees = cpu_profiler.collect()
        if cpu_profiler.level >= ProfileLevel.FINE and cpu_trees:
            cpu_stats = aggregate_region_means([cpu_trees])
            cpu_row: dict[str, Any] = {"train/epoch": epoch}
            for qualified, vals in cpu_stats.items():
                cpu_row[f"cpu_profile/train/{qualified}/mean_ms"] = vals["mean_ms"]
            with cpu_profiler.region("profile_log", level=ProfileLevel.FINE):
                run.log(cpu_row)

        if math.isnan(train_loss) or math.isnan(validation_loss):
            finish_reason = "NaN"
            break

        with cpu_profiler.region("early_stopping", level=ProfileLevel.FINE):
            stop_decision = _resolve_early_stopping(
                early_stopping_criteria,
                epoch=epoch,
                optimizer_step=optimizer_step - 1,
                train_loss=train_loss,
                validation_loss=validation_loss,
            )
        if stop_decision.stop:
            finish_reason = "early_stop"
            early_stop_detail = stop_decision.reason
            break

        if optimizer_step > config.max_iterations:
            finish_reason = "max_iter"
            break

    total_duration_s = time.time() - total_start
    iterations_completed = optimizer_step - 1

    run.summary["train/final_loss"] = final_train_loss
    run.summary["validation/final_loss"] = final_validation_loss
    run.summary["train/epochs_completed"] = epoch
    run.summary["train/iterations_completed"] = iterations_completed
    run.summary["train/total_duration_s"] = total_duration_s
    run.summary["finish/reason"] = finish_reason
    if early_stop_detail:
        run.summary["finish/early_stop_detail"] = early_stop_detail

    # Cumulative per-region CPU totals (fine profiling only). The dashboard's
    # training-breakdown plots read these; "other" is train/total_duration_s
    # minus their sum, so a small "other" means the regions account for the
    # epoch CPU time.
    for region_name, total_s in cpu_profiler.totals_s().items():
        run.summary[f"cpu_profile/train/{region_name}/total_s"] = total_s

    return TrainingLoopResult(
        finish_reason=f"{finish_reason} ({early_stop_detail})"
        if early_stop_detail
        else finish_reason,
        epochs_completed=epoch,
        iterations_completed=iterations_completed,
        final_train_loss=final_train_loss,
        final_validation_loss=final_validation_loss,
        total_duration_s=total_duration_s,
        history=history,
    )
