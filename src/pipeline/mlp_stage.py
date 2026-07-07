"""MLP surrogate backend.

Drives :func:`pipeline.hpo.run_hpo` to evaluate one MLP per trial.
The per-trial body (:func:`_mlp_trial_body`) builds a fresh
:class:`TrainableMLP` from the trial-suggested hyperparameters merged
over :class:`MLPDefaults`, trains it on the shared dataset, and runs
the evaluation step. Trial isolation (per-trial failures) is owned by
the runner.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import slangpy as spy

from adapter.NeuralAttachment import NeuralAttachment
from common.CpuProfiler import CpuProfiler, ProfileLevel
from common.GpuProfiler import GpuProfiler
from common.Logger import LogCategory
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import (
    Activation,
    CoopVecModule,
    ExponentialAct,
    FrequencyEncoding,
    InferenceModule,
    LeakyReLUAct,
    LinearAct,
    ModuleChain,
    NoneAct,
    ReLUAct,
    ShiftedExponentialAct,
    SigmoidAct,
    SwishAct,
    TanhAct,
    TrainableMLP,
)
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.training import (
    ConstantLearningRateScheduler,
    NoEarlyStopping,
    PatienceEarlyStopping,
    TrainingLoopConfig,
    train_model,
)

from .config import EarlyStoppingConfig, MLPDefaults, PipelineConfig
from .dataset_stage import DatasetPayload
from .errors import TrialFailure
from .evaluation_stage import run_evaluation
from .hpo import (
    HpoResult,
    HpoSpec,
    TrialContext,
    TrialOutcome,
    TrialSuggestion,
    run_hpo,
)
from .objectives import build_objective
from .runtime import log
from .surrogate import ModelContext


_ACTIVATIONS: dict[str, type[Activation]] = {
    "none": NoneAct,
    "linear": LinearAct,
    "exponential": ExponentialAct,
    "shifted_exponential": ShiftedExponentialAct,
    "relu": ReLUAct,
    "leaky_relu": LeakyReLUAct,
    "sigmoid": SigmoidAct,
    "swish": SwishAct,
    "tanh": TanhAct,
}

_DTYPES: dict[str, spy.DataType] = {
    "float16": spy.DataType.float16,
    "float32": spy.DataType.float32,
}


# ---------------------------------------------------------------------------
# Per-trial config — the merge of MLPDefaults + trial-proposed params.
# ---------------------------------------------------------------------------


@dataclass
class _TrialHParams:
    dtype: str
    hidden_layers: int
    hidden_width: int
    hidden_act: str
    output_act: str
    frequency_encoding_freqs: int
    learning_rate: float
    grad_scale: float
    batch_size: int
    max_iterations: int
    early_stopping: EarlyStoppingConfig
    loss: str
    shuffle_training_samples: bool

    @classmethod
    def merge(cls, defaults: MLPDefaults, sample: dict[str, Any]) -> "_TrialHParams":
        es = sample.get("early_stopping") or {}
        return cls(
            dtype=str(sample.get("dtype", defaults.dtype)),
            hidden_layers=int(sample.get("hidden_layers", defaults.hidden_layers)),
            hidden_width=int(sample.get("hidden_width", defaults.hidden_width)),
            hidden_act=str(sample.get("hidden_act", defaults.hidden_act)),
            output_act=str(sample.get("output_act", defaults.output_act)),
            frequency_encoding_freqs=int(
                sample.get(
                    "frequency_encoding_freqs", defaults.frequency_encoding_freqs
                )
            ),
            learning_rate=float(sample.get("learning_rate", defaults.learning_rate)),
            grad_scale=float(sample.get("grad_scale", defaults.grad_scale)),
            batch_size=int(sample.get("batch_size", defaults.batch_size)),
            max_iterations=int(sample.get("max_iterations", defaults.max_iterations)),
            early_stopping=EarlyStoppingConfig(
                enabled=bool(es.get("enabled", defaults.early_stopping.enabled)),
                patience=int(es.get("patience", defaults.early_stopping.patience)),
                min_delta=float(es.get("min_delta", defaults.early_stopping.min_delta)),
            ),
            loss=str(sample.get("loss", defaults.loss)),
            shuffle_training_samples=bool(
                sample.get(
                    "shuffle_training_samples", defaults.shuffle_training_samples
                )
            ),
        )


def _resolve_activation(name: str) -> Activation:
    cls = _ACTIVATIONS.get(name.lower())
    if cls is None:
        raise TrialFailure(
            f"Unknown activation '{name}'. Choices: {sorted(_ACTIVATIONS)}"
        )
    return cls()


def _resolve_dtype(name: str) -> spy.DataType:
    dtype = _DTYPES.get(name.lower())
    if dtype is None:
        raise TrialFailure(f"Unsupported dtype '{name}'. Choices: {sorted(_DTYPES)}")
    return dtype


def _build_model(
    *,
    device: spy.Device,
    hp: _TrialHParams,
    fan_in: int,
    fan_out: int,
) -> CoopVecModule:
    dtype = _resolve_dtype(hp.dtype)
    if hp.frequency_encoding_freqs > 0:
        encoding = FrequencyEncoding(dtype, fan_in, hp.frequency_encoding_freqs)
        mlp = TrainableMLP(
            device=device,
            dtype=dtype,
            num_hidden_layers=hp.hidden_layers,
            input_width=encoding.fan_out,
            hidden_width=hp.hidden_width,
            output_width=fan_out,
            hidden_act=_resolve_activation(hp.hidden_act),
            output_act=_resolve_activation(hp.output_act),
        )
        return ModuleChain(encoding, mlp)
    return TrainableMLP(
        device=device,
        dtype=dtype,
        num_hidden_layers=hp.hidden_layers,
        input_width=fan_in,
        hidden_width=hp.hidden_width,
        output_width=fan_out,
        hidden_act=_resolve_activation(hp.hidden_act),
        output_act=_resolve_activation(hp.output_act),
    )


def _loss_name(loss: str, fan_out: int) -> str:
    return f"rtxns::mlp::{loss}<float, {fan_out}>"


def _log_spaced_epochs(base: float, max_epoch: int) -> set[int]:
    """Epochs ``ceil(base**k)`` for ``k = 0, 1, 2, …`` up to ``max_epoch``.

    Deduped (successive powers can round to the same epoch). ``base > 1`` is
    enforced by config validation, so the sequence is strictly growing and the
    loop always terminates.
    """
    epochs: set[int] = set()
    k = 0
    while True:
        epoch = math.ceil(base**k)
        if epoch > max_epoch:
            break
        epochs.add(epoch)
        k += 1
    return epochs


def _serialise_inference(
    *,
    device: spy.Device,
    model: CoopVecModule,
    trial_id: str,
    trial_dir: Path,
    base_infer_path: Path,
    shaders_dir: Path,
) -> tuple[Path, InferenceModule]:
    """Write weights and produce a per-trial inference shader with defines inlined."""
    model_dict = model.serialize()
    (trial_dir / "weights.json").write_text(
        json.dumps(model_dict, indent=2), encoding="utf-8"
    )

    inference_model = InferenceModule(device, model_dict)
    defines = (
        f"#define MODEL_TYPE {inference_model.inference_type_name}\n"
        f"#define MODEL_INITIALIZER {inference_model.get_initializer()}\n"
        f"#define VECTOR_FORMAT {inference_model.elem_name}\n"
    )

    (trial_dir / "model_initializer_autogen.h").write_text(defines, encoding="utf-8")

    base_source = base_infer_path.read_text(encoding="utf-8")
    trial_source = base_source.replace(
        '#include "model_initializer_autogen.h"', defines.rstrip("\n"), 1
    )
    trial_infer_path = (
        shaders_dir / f"{base_infer_path.stem}_{trial_id}{base_infer_path.suffix}"
    )
    trial_infer_path.write_text(trial_source, encoding="utf-8")

    return trial_infer_path, inference_model


# ---------------------------------------------------------------------------
# Trial body
# ---------------------------------------------------------------------------


def _mlp_trial_body(suggestion: TrialSuggestion, ctx: TrialContext) -> TrialOutcome:
    """Build + train + evaluate one MLP. The runner owns error handling."""
    logger = log()
    pipeline_cfg: PipelineConfig = ctx.pipeline_cfg
    defaults = pipeline_cfg.model.mlp
    payload: DatasetPayload = ctx.dataset_payload
    run = ctx.wandb_run

    hp = _TrialHParams.merge(defaults, suggestion.params)
    trial_dir = ctx.paths.trial_dir(suggestion.trial_id)
    (trial_dir / "hparams.json").write_text(
        json.dumps(asdict(hp), indent=2), encoding="utf-8"
    )

    logger.info(
        f"[trial {suggestion.trial_id}] hl={hp.hidden_layers} hw={hp.hidden_width} "
        f"freqs={hp.frequency_encoding_freqs} lr={hp.learning_rate:.4g} "
        f"act={hp.hidden_act}/{hp.output_act}",
        category=LogCategory.TRAINING,
    )

    model = _build_model(
        device=ctx.device,
        hp=hp,
        fan_in=payload.fan_in,
        fan_out=payload.fan_out,
    )

    train_cfg = TrainingLoopConfig(
        batch_size=hp.batch_size,
        max_iterations=hp.max_iterations,
        grad_scale=hp.grad_scale,
        random_seed=pipeline_cfg.dataset.random_seed if pipeline_cfg.dataset else 7,
        shuffle_training_samples=hp.shuffle_training_samples,
    )
    scheduler = ConstantLearningRateScheduler(learning_rate=hp.learning_rate)
    if hp.early_stopping.enabled:
        early_stopping = PatienceEarlyStopping(
            patience=hp.early_stopping.patience,
            min_delta=hp.early_stopping.min_delta,
        )
    else:
        early_stopping = NoEarlyStopping()
    batch_provider = InMemoryDatasetBatchProvider(
        device=ctx.device,
        training_buffer=payload.train_buffer,
        validation_buffer=payload.validation_buffer,
    )

    profiling_cfg = pipeline_cfg.profiling
    # Always construct a profiler — when timestamps are off it is a cheap
    # markers-only instance that still emits push_debug_group / pop_debug_group
    # so Nsight captures stay readable. The slot pool only allocates when
    # timestamps are enabled.
    batches_per_epoch = max(
        1, math.ceil(int(batch_provider.training_sample_count) / hp.batch_size)
    )
    # Slot budget per epoch: epoch + (train_step + reduction) * batches +
    # validation_eval + validation reduction + headroom.
    epoch_slot_budget = max(
        profiling_cfg.max_regions,
        2 * batches_per_epoch + 16,
    )
    train_profiler = GpuProfiler(
        device=ctx.device,
        timestamps_enabled=profiling_cfg.timestamps_enabled,
        max_regions=epoch_slot_budget,
    )
    # One CPU profiler per trial — wraps training (fine sub-regions inside the
    # loop) and the evaluation call below (coarse). Disabled by default, so its
    # presence on the hot path is near-free and needs no None-checks downstream.
    cpu_profiler = CpuProfiler(level=profiling_cfg.cpu_level)

    # Optional intermediate-weight checkpointing at log-spaced epochs. Built only
    # when enabled — otherwise on_epoch_end stays None and the training loop does
    # no GPU readback and no disk I/O for it. serialize() (the GPU->CPU download)
    # runs only on scheduled epochs.
    on_epoch_end = None
    checkpoint_cfg = pipeline_cfg.checkpoint
    if checkpoint_cfg.enabled:
        max_epochs = max(1, math.ceil(hp.max_iterations / batches_per_epoch))
        checkpoint_epochs = _log_spaced_epochs(checkpoint_cfg.base, max_epochs)

        def _write_checkpoint(epoch: int) -> None:
            if epoch not in checkpoint_epochs:
                return
            model_dict = model.serialize()
            (trial_dir / f"weights_epoch{epoch:05d}.json").write_text(
                json.dumps(model_dict), encoding="utf-8"
            )

        on_epoch_end = _write_checkpoint

    train_result = train_model(
        model=model,
        device=ctx.device,
        run=run,
        batch_provider=batch_provider,
        learning_rate_scheduler=scheduler,
        early_stopping_criteria=early_stopping,
        loss_name=_loss_name(hp.loss, payload.fan_out),
        config=train_cfg,
        profiler=train_profiler,
        cpu_profiler=cpu_profiler,
        profile_log_per_epoch=profiling_cfg.log_per_step_to_wandb,
        on_epoch_end=on_epoch_end,
    )
    run.summary["train/finish_reason"] = train_result.finish_reason
    run.summary["train/iterations"] = train_result.iterations_completed
    run.summary["train/duration_s"] = train_result.total_duration_s
    run.summary["train/final_train_loss"] = train_result.final_train_loss
    run.summary["train/final_validation_loss"] = train_result.final_validation_loss

    trial_infer_path, inference_model = _serialise_inference(
        device=ctx.device,
        model=model,
        trial_id=suggestion.trial_id,
        trial_dir=trial_dir,
        base_infer_path=ctx.inference_shader_path,
        shaders_dir=ctx.paths.shaders,
    )

    def _attach(renderer: FragmentRenderer) -> None:
        renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

    with cpu_profiler.region("evaluation", level=ProfileLevel.COARSE):
        eval_result = run_evaluation(
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=trial_infer_path,
            render=pipeline_cfg.render,
            eval_config=pipeline_cfg.evaluation,
            trajectory=ctx.evaluation_trajectory,
            attach_inference=_attach,
            output_dir=trial_dir,
            wandb_run=run,
            eval_run_name=suggestion.trial_id,
            reference_performance=ctx.reference_performance,
        )

    metrics: dict[str, float] = {
        "error": float(eval_result.error_mean),
        "speedup": float(eval_result.speedup_ratio),
        "error_std": float(eval_result.error_std),
        "reference_time_ms_mean": float(eval_result.reference_time_ms_mean),
        "inference_time_ms_mean": float(eval_result.inference_time_ms_mean),
    }
    run.summary["eval/metric_name"] = eval_result.metric_name
    run.summary["perf/reference/time_ms_mean"] = metrics["reference_time_ms_mean"]
    run.summary["perf/inference/time_ms_mean"] = metrics["inference_time_ms_mean"]

    logger.info(
        f"[trial {suggestion.trial_id}] succeeded — "
        f"{eval_result.metric_name}={metrics['error']:.6g}  "
        f"speedup={metrics['speedup']:.3f}x",
        category=LogCategory.TRAINING,
    )
    return TrialOutcome(
        trial_id=suggestion.trial_id,
        status="succeeded",
        metrics=metrics,
        extra={"finish_reason": train_result.finish_reason},
    )


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------


class MLPStage:
    """Hand off MLP trials to :func:`run_hpo`."""

    name = "mlp"

    def optimize(self, ctx: ModelContext) -> HpoResult:
        spec = _build_hpo_spec(ctx.config)
        trial_ctx = TrialContext(
            pipeline_cfg=ctx.config,
            paths=ctx.paths,
            device=ctx.device,
            shader_config=ctx.shader_config,
            canonical_shader_path=ctx.canonical_shader_path,
            inference_shader_path=ctx.inference_shader_path,
            shader_dir=ctx.shader_dir,
            target_info=ctx.target_info,
            dataset_payload=ctx.dataset_payload,
            evaluation_trajectory=ctx.evaluation_trajectory,
            reference_performance=ctx.reference_performance,
        )
        return run_hpo(
            spec=spec, ctx=trial_ctx, trial_fn=_mlp_trial_body, backend_name=self.name
        )


def _build_hpo_spec(config: PipelineConfig) -> HpoSpec:
    """Convert the validated :class:`HpoConfig` into the runner's :class:`HpoSpec`."""
    hpo = config.hpo
    objective = None
    if hpo.objective.mode == "single":
        objective = build_objective(
            hpo.objective.formula_name, {"k": hpo.objective.formula_k}
        )
    return HpoSpec(
        optimizer=hpo.optimizer,
        strategy=hpo.strategy,
        trials=hpo.trials,
        parameters=list(hpo.parameters),
        objective_mode=hpo.objective.mode,
        objective=objective,
        constraints=hpo.constraints,
        wandb=dict(hpo.wandb),
        ax=dict(hpo.ax),
    )
