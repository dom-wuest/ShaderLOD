from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, cast

import numpy as np
import slangpy as spy
import wandb
from slangpy.experimental.gridarg import grid

from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import CoopVecModule
from training_buffer.TrainingBuffer import TrainingBuffer, TrainingBufferAttachment

TRAINING_LOOP_SHADER_PATH = Path(__file__).parent / "shaders" / "training.slang"


class LearningRateScheduler(Protocol):
    def get_learning_rate(self, optimizer_step: int) -> float:
        """Return the learning rate for the given 1-based optimizer step."""
        raise NotImplementedError(
            "LearningRateScheduler must implement get_learning_rate(...)"
        )


class UniformSamplingStrategy(Protocol):
    def sample_uniforms(
        self, *, phase: str, epoch: int, render_index: int
    ) -> dict[str, Any]:
        """Return renderer uniforms for collecting one render pass of samples."""
        raise NotImplementedError(
            "UniformSamplingStrategy must implement sample_uniforms(...)"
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
class TimeUniformSampler:
    """Uniformly sample iTime within a configured interval for each render."""

    resolution: tuple[float, float]
    time_interval: tuple[float, float] = (0.0, 1.0)
    start_frame: int = 0
    mouse: tuple[float, float] = (0.0, 0.0)
    random_seed: int | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        min_time, max_time = self.time_interval
        if max_time < min_time:
            raise ValueError("time_interval must satisfy min_time <= max_time")
        self._rng = np.random.default_rng(self.random_seed)

    def sample_uniforms(
        self, *, phase: str, epoch: int, render_index: int
    ) -> dict[str, Any]:
        frame = self.start_frame + render_index
        min_time, max_time = self.time_interval
        sampled_time = float(self._rng.uniform(min_time, max_time))
        return {
            "iResolution": self.resolution,
            "iMouse": self.mouse,
            "iFrame": frame,
            "iTime": sampled_time,
        }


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
    samples_per_epoch: int
    max_iterations: int
    validation_samples: int | None = None
    training_buffer_capacity: int | None = None
    training_buffer_dtype: spy.DataType = spy.DataType.float32
    training_buffer_name_prefix: str = "tb"
    training_buffer_acceptance_probability: float = 1.0
    grad_scale: float = 128.0
    shuffle_training_samples: bool = True
    random_seed: int = 12345
    max_sample_collection_renders: int = 10_000
    log_initial_dataset_artifact: bool = True
    dataset_artifact_name: str = "training-dataset"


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


def _safe_count(buffer: TrainingBuffer) -> int:
    return min(int(buffer.get_count()), int(buffer.num_elems))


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


def _sample_uniforms(
    strategy: UniformSamplingStrategy
    | Callable[..., dict[str, Any]]
    | Callable[[str, int, int], dict[str, Any]],
    *,
    phase: str,
    epoch: int,
    render_index: int,
) -> dict[str, Any]:
    if hasattr(strategy, "sample_uniforms"):
        uniforms = strategy.sample_uniforms(
            phase=phase,
            epoch=epoch,
            render_index=render_index,
        )
    else:
        if not callable(strategy):
            raise TypeError(
                "Uniform sampling strategy must define sample_uniforms(...) or be callable."
            )
        strategy_fn = cast(Callable[..., dict[str, Any]], strategy)
        uniforms = strategy_fn(phase=phase, epoch=epoch, render_index=render_index)

    if uniforms is None:
        return {}
    if not isinstance(uniforms, dict):
        raise TypeError(
            "Uniform sampling strategy must return a dict[str, Any] of renderer uniforms."
        )
    return uniforms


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


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _collect_samples(
    *,
    renderer: FragmentRenderer,
    target_buffer: TrainingBuffer,
    target_count: int,
    uniform_sampling_strategy: UniformSamplingStrategy
    | Callable[..., dict[str, Any]]
    | Callable[[str, int, int], dict[str, Any]],
    phase: str,
    epoch: int,
    start_render_index: int,
    max_renders: int,
) -> tuple[int, int, float, list[dict[str, Any]]]:
    target_buffer.clear()

    render_index = start_render_index
    renders_used = 0
    start = time.time()
    uniforms_used: list[dict[str, Any]] = []

    while _safe_count(target_buffer) < target_count:
        if renders_used >= max_renders:
            raise RuntimeError(
                f"Unable to collect {target_count} samples for phase '{phase}' within "
                f"{max_renders} render calls. Check your shader append rate or increase "
                "max_sample_collection_renders."
            )

        uniforms = _sample_uniforms(
            uniform_sampling_strategy,
            phase=phase,
            epoch=epoch,
            render_index=render_index,
        )
        uniforms_used.append(uniforms)
        renderer.render(uniforms)

        render_index += 1
        renders_used += 1

    duration_s = time.time() - start
    return render_index, renders_used, duration_s, uniforms_used


def _build_epoch_indices(
    *,
    rng: np.random.Generator,
    sample_count: int,
    required_count: int,
    shuffle: bool,
) -> np.ndarray:
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0")

    indices = np.empty((required_count,), dtype=np.uint32)
    filled = 0

    while filled < required_count:
        if shuffle:
            chunk = rng.permutation(sample_count).astype(np.uint32, copy=False)
        else:
            chunk = np.arange(sample_count, dtype=np.uint32)

        take = min(sample_count, required_count - filled)
        indices[filled : filled + take] = chunk[:take]
        filled += take

    return indices


def _evaluate_dataset_loss(
    *,
    device: spy.Device,
    eval_dataset_loss_fn: Any,
    model: CoopVecModule,
    dataset: TrainingBuffer,
    sample_count: int,
    sample_loss_buffer: spy.NDBuffer,
) -> float:
    cmd = device.create_command_encoder()
    eval_dataset_loss_fn.append_to(
        cmd,
        model,
        dataset,
        sample_loss_buffer,
        sampleIndex=grid((sample_count,)),
    )
    device.submit_command_buffer(cmd.finish())
    device.wait()

    loss_np = sample_loss_buffer.to_numpy()[:sample_count]
    return float(np.mean(loss_np))


def _log_initial_dataset_artifact(
    *,
    run: wandb.Run,
    config: TrainingLoopConfig,
    train_samples: np.ndarray,
    validation_samples: np.ndarray,
) -> None:
    artifact_name = f"{config.dataset_artifact_name}-{run.id}"
    artifact = wandb.Artifact(name=artifact_name, type="dataset")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as temp_file:
            temp_path = Path(temp_file.name)

        np.savez_compressed(
            temp_path,
            training_samples=train_samples,
            validation_samples=validation_samples,
        )

        artifact.add_file(str(temp_path), name="samples.npz")
        run.log_artifact(artifact)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def train_model(
    *,
    model: CoopVecModule,
    device: spy.Device,
    run: wandb.Run,
    renderer: FragmentRenderer,
    learning_rate_scheduler: LearningRateScheduler | Callable[[int], float],
    uniform_sampling_strategy: UniformSamplingStrategy
    | Callable[..., dict[str, Any]]
    | Callable[[str, int, int], dict[str, Any]],
    early_stopping_criteria: EarlyStoppingCriterion | Callable[..., Any],
    loss_name: str,
    config: TrainingLoopConfig,
) -> TrainingLoopResult:
    """
    Train a CoopVecModule from renderer-generated input/output samples.

    The renderer shader must append each sample as [inputs..., outputs...] into a
    TrainingBuffer with prefix fields matching config.training_buffer_name_prefix.
    """
    if config.batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if config.samples_per_epoch <= 0:
        raise ValueError("samples_per_epoch must be > 0")
    if config.max_iterations <= 0:
        raise ValueError("max_iterations must be > 0")
    if config.grad_scale <= 0.0:
        raise ValueError("grad_scale must be > 0")

    loss_name = loss_name.strip()
    if not loss_name:
        raise ValueError("loss_name must be a non-empty Slang loss type name")

    num_features = int(model.fan_in + model.fan_out)
    validation_samples = (
        config.batch_size
        if config.validation_samples is None
        else config.validation_samples
    )
    if validation_samples <= 0:
        raise ValueError("validation_samples must be > 0")

    train_capacity = (
        config.samples_per_epoch
        if config.training_buffer_capacity is None
        else config.training_buffer_capacity
    )
    if train_capacity < config.samples_per_epoch:
        raise ValueError(
            "training_buffer_capacity must be >= samples_per_epoch to collect one epoch"
        )

    if model.elem_name != "half":
        raise ValueError(
            "train_model currently supports half-precision CoopVec models only "
            f"(got '{model.elem_name}')."
        )

    if config.training_buffer_dtype != spy.DataType.float32:
        raise ValueError(
            "train_model currently expects training_buffer_dtype=spy.DataType.float32 "
            "because training samples are consumed as float values in the shader."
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

    train_buffer = TrainingBuffer(
        device=device,
        dtype=config.training_buffer_dtype,
        elem_size=num_features,
        num_elems=train_capacity,
        acceptance_probability=config.training_buffer_acceptance_probability,
    )
    validation_buffer = TrainingBuffer(
        device=device,
        dtype=config.training_buffer_dtype,
        elem_size=num_features,
        num_elems=validation_samples,
        acceptance_probability=config.training_buffer_acceptance_probability,
    )

    train_attachment = TrainingBufferAttachment(
        train_buffer, name_prefix=config.training_buffer_name_prefix
    )
    validation_attachment = TrainingBufferAttachment(
        validation_buffer, name_prefix=config.training_buffer_name_prefix
    )

    batch_index_buffer = spy.NDBuffer(device, "uint", shape=(config.batch_size,))
    max_loss_samples = max(train_capacity, validation_samples)
    sample_loss_buffer = spy.NDBuffer(device, "float", shape=(max_loss_samples,))

    rng = np.random.default_rng(seed=config.random_seed)
    num_batches_per_epoch = math.ceil(config.samples_per_epoch / config.batch_size)
    loss_scale = config.grad_scale / config.batch_size

    run.define_metric("train/epoch")
    run.define_metric("train/*", step_metric="train/epoch")
    run.define_metric("validation/*", step_metric="train/epoch")

    optimizer_step = 1
    epoch = 0
    finish_reason = "max_iter"
    early_stop_detail = ""
    history: list[dict[str, Any]] = []
    final_train_loss = float("nan")
    final_validation_loss = float("nan")

    validation_render_index = 0
    training_render_index = 0
    total_start = time.time()

    renderer.attach(validation_attachment)
    try:
        (
            validation_render_index,
            validation_renders,
            validation_collect_duration_s,
            validation_uniforms_used,
        ) = _collect_samples(
            renderer=renderer,
            target_buffer=validation_buffer,
            target_count=validation_samples,
            uniform_sampling_strategy=uniform_sampling_strategy,
            phase="validation",
            epoch=0,
            start_render_index=validation_render_index,
            max_renders=config.max_sample_collection_renders,
        )
    finally:
        renderer.detach(validation_attachment)

    validation_count = _safe_count(validation_buffer)
    if validation_count < validation_samples:
        raise RuntimeError(
            f"Collected only {validation_count}/{validation_samples} validation samples"
        )

    run.log(
        {
            "train/epoch": 0,
            "validation/sample_collection_duration_s": validation_collect_duration_s,
            "validation/sample_collection_renders": validation_renders,
            "validation/sample_collection_uniforms": _to_json_safe(
                validation_uniforms_used
            ),
        }
    )

    renderer.attach(train_attachment)
    initial_artifact_logged = not config.log_initial_dataset_artifact

    try:
        while optimizer_step <= config.max_iterations:
            epoch += 1
            epoch_start = time.time()

            (
                training_render_index,
                train_renders,
                train_collect_duration_s,
                train_uniforms_used,
            ) = _collect_samples(
                renderer=renderer,
                target_buffer=train_buffer,
                target_count=config.samples_per_epoch,
                uniform_sampling_strategy=uniform_sampling_strategy,
                phase="train",
                epoch=epoch,
                start_render_index=training_render_index,
                max_renders=config.max_sample_collection_renders,
            )

            train_count = _safe_count(train_buffer)
            if train_count < config.samples_per_epoch:
                raise RuntimeError(
                    f"Collected only {train_count}/{config.samples_per_epoch} training samples"
                )

            if not initial_artifact_logged:
                train_samples = train_buffer.get_data()[
                    : config.samples_per_epoch
                ].copy()
                val_samples = validation_buffer.get_data()[:validation_samples].copy()
                _log_initial_dataset_artifact(
                    run=run,
                    config=config,
                    train_samples=train_samples,
                    validation_samples=val_samples,
                )
                initial_artifact_logged = True

            epoch_indices = _build_epoch_indices(
                rng=rng,
                sample_count=config.samples_per_epoch,
                required_count=num_batches_per_epoch * config.batch_size,
                shuffle=config.shuffle_training_samples,
            )

            train_start = time.time()
            batches_run = 0
            last_learning_rate = 0.0

            for batch_idx in range(num_batches_per_epoch):
                if optimizer_step > config.max_iterations:
                    break

                begin = batch_idx * config.batch_size
                end = begin + config.batch_size
                batch_indices = epoch_indices[begin:end]
                batch_index_buffer.copy_from_numpy(batch_indices)

                learning_rate = _resolve_learning_rate(
                    learning_rate_scheduler, optimizer_step
                )
                last_learning_rate = learning_rate

                cmd = device.create_command_encoder()
                train_batch_fn.append_to(
                    cmd,
                    model,
                    train_buffer,
                    batch_index_buffer,
                    lossScale=loss_scale,
                    sampleSlot=grid((config.batch_size,)),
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

                device.submit_command_buffer(cmd.finish())
                device.wait()

                optimizer_step += 1
                batches_run += 1

            train_duration_s = time.time() - train_start

            train_loss = _evaluate_dataset_loss(
                device=device,
                eval_dataset_loss_fn=eval_dataset_loss_fn,
                model=model,
                dataset=train_buffer,
                sample_count=config.samples_per_epoch,
                sample_loss_buffer=sample_loss_buffer,
            )

            validation_start = time.time()
            validation_loss = _evaluate_dataset_loss(
                device=device,
                eval_dataset_loss_fn=eval_dataset_loss_fn,
                model=model,
                dataset=validation_buffer,
                sample_count=validation_samples,
                sample_loss_buffer=sample_loss_buffer,
            )
            validation_duration_s = time.time() - validation_start

            epoch_duration_s = time.time() - epoch_start
            final_train_loss = train_loss
            final_validation_loss = validation_loss

            epoch_log = {
                "train/epoch": epoch,
                "train/optimizer_step": optimizer_step - 1,
                "train/loss": train_loss,
                "train/num_samples": config.samples_per_epoch,
                "train/num_batches": batches_run,
                "train/learning_rate_last": last_learning_rate,
                "train/epoch_duration_s": epoch_duration_s,
                "train/sample_collection_duration_s": train_collect_duration_s,
                "train/training_duration_s": train_duration_s,
                "train/sample_collection_renders": train_renders,
                "train/sample_collection_uniforms": _to_json_safe(train_uniforms_used),
                "validation/loss": validation_loss,
                "validation/num_samples": validation_samples,
                "validation/duration_s": validation_duration_s,
            }
            run.log(epoch_log)
            history.append(epoch_log)
            train_buffer.clear()

            if math.isnan(train_loss) or math.isnan(validation_loss):
                finish_reason = "NaN"
                break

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
    finally:
        renderer.detach(train_attachment)

    total_duration_s = time.time() - total_start
    iterations_completed = optimizer_step - 1

    run.summary["train/final_loss"] = final_train_loss
    run.summary["validation/final_loss"] = final_validation_loss
    run.summary["train/epochs_completed"] = epoch
    run.summary["train/iterations_completed"] = iterations_completed
    run.summary["train/total_duration_s"] = total_duration_s
    run.summary["finish/reason"] = finish_reason
    run.summary["validation/sample_collection_duration_s"] = (
        validation_collect_duration_s
    )
    run.summary["validation/sample_collection_renders"] = validation_renders
    if early_stop_detail:
        run.summary["finish/early_stop_detail"] = early_stop_detail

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
