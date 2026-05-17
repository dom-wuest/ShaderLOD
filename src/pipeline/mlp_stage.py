"""MLP surrogate backend.

Runs a W&B sweep over the configured hyperparameter space; each sample
trains a fresh :class:`TrainableMLP` on the shared dataset and evaluates
it against the canonical shader.

Trial isolation: any exception inside :func:`_run_trial` is caught,
logged, and recorded as a failed :class:`TrialOutcome` so the sweep can
continue.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import slangpy as spy
import wandb

from adapter.NeuralAttachment import NeuralAttachment
from common.Logger import LogCategory
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import (
    Activation,
    CoopVecModule,
    FrequencyEncoding,
    InferenceModule,
    LeakyReLUAct,
    LinearAct,
    ModuleChain,
    NoneAct,
    ReLUAct,
    SigmoidAct,
    TanhAct,
    TrainableMLP,
)
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.training import (
    ConstantLearningRateScheduler,
    PatienceEarlyStopping,
    TrainingLoopConfig,
    train_model,
)

from .config import EarlyStoppingConfig, ModelDefaults, PipelineConfig
from .efficiency import compute_efficiency_score, sweep_metric_for_objective
from .dataset_stage import DatasetPayload
from .errors import TrialFailure
from .evaluation_stage import run_evaluation
from .runtime import log
from .surrogate import SurrogateContext, SurrogateResult, TrialOutcome


_ACTIVATIONS: dict[str, type[Activation]] = {
    "none": NoneAct,
    "linear": LinearAct,
    "relu": ReLUAct,
    "leaky_relu": LeakyReLUAct,
    "sigmoid": SigmoidAct,
    "tanh": TanhAct,
}

_DTYPES: dict[str, spy.DataType] = {
    "float16": spy.DataType.float16,
    "float32": spy.DataType.float32,
}


# ---------------------------------------------------------------------------
# Per-trial config — the merge of model_defaults + sweep sample.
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
    def merge(cls, defaults: ModelDefaults, sweep: dict[str, Any]) -> "_TrialHParams":
        es = sweep.get("early_stopping") or {}
        return cls(
            dtype=str(sweep.get("dtype", defaults.dtype)),
            hidden_layers=int(sweep.get("hidden_layers", defaults.hidden_layers)),
            hidden_width=int(sweep.get("hidden_width", defaults.hidden_width)),
            hidden_act=str(sweep.get("hidden_act", defaults.hidden_act)),
            output_act=str(sweep.get("output_act", defaults.output_act)),
            frequency_encoding_freqs=int(
                sweep.get("frequency_encoding_freqs", defaults.frequency_encoding_freqs)
            ),
            learning_rate=float(sweep.get("learning_rate", defaults.learning_rate)),
            grad_scale=float(sweep.get("grad_scale", defaults.grad_scale)),
            batch_size=int(sweep.get("batch_size", defaults.batch_size)),
            max_iterations=int(sweep.get("max_iterations", defaults.max_iterations)),
            early_stopping=EarlyStoppingConfig(
                patience=int(es.get("patience", defaults.early_stopping.patience)),
                min_delta=float(es.get("min_delta", defaults.early_stopping.min_delta)),
            ),
            loss=str(sweep.get("loss", defaults.loss)),
            shuffle_training_samples=bool(
                sweep.get("shuffle_training_samples", defaults.shuffle_training_samples)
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


def _serialise_inference(
    *,
    device: spy.Device,
    model: CoopVecModule,
    trial_id: str,
    trial_dir: Path,
    base_infer_path: Path,
    shaders_dir: Path,
) -> tuple[Path, InferenceModule]:
    """Write weights and produce a per-trial inference shader with defines inlined.

    A unique shader file is written to ``shaders_dir`` for each trial so that
    ``device.load_program`` (which caches by path) compiles a fresh program
    reflecting the trial's MLP architecture. The three ``#define`` lines are
    written into the shader directly, replacing the ``#include`` directive that
    appeared in the base template. A copy of those defines is kept in
    ``trial_dir`` for reproducibility.

    Returns ``(trial_infer_path, inference_model)``.
    """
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

    # Per-trial copy for debugging / reproducibility.
    (trial_dir / "model_initializer_autogen.h").write_text(defines, encoding="utf-8")

    # Produce a per-trial shader file with the defines inlined so each trial
    # compiles against its own unique path, defeating the program cache.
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
# MLPStage
# ---------------------------------------------------------------------------


class MLPStage:
    """W&B sweep + per-trial training/evaluation for the MLP backend."""

    name = "mlp"

    def optimize(self, ctx: SurrogateContext) -> SurrogateResult:
        logger = log()
        sweep_cfg = ctx.config.optimization.sweep
        wandb_cfg = ctx.config.optimization.wandb
        ctx.paths.sweep.mkdir(exist_ok=True)
        ctx.paths.trials.mkdir(exist_ok=True)

        # When no sweep parameters are defined W&B rejects the sweep config.
        # Run trials directly in a plain loop instead, grouped so they appear
        # together in the W&B UI.
        is_fixed_run = not sweep_cfg.parameters and not sweep_cfg.sweep_id

        outcomes: list[TrialOutcome] = []
        start = time.time()

        if is_fixed_run:
            group = ctx.paths.root.name
            logger.info(
                f"No sweep parameters — running {sweep_cfg.count} fixed trial(s) "
                f"(group={group})",
                category=LogCategory.TRAINING,
            )
            for _ in range(sweep_cfg.count):
                outcome = _run_trial(
                    ctx,
                    wandb_cfg=wandb_cfg,
                    extra_tags=["fixed-trial"],
                    group=group,
                )
                outcomes.append(outcome)
        else:
            sweep_id = sweep_cfg.sweep_id
            if sweep_id:
                logger.info(
                    f"Attaching to existing W&B sweep {sweep_id}",
                    category=LogCategory.TRAINING,
                )
            else:
                sweep_definition = {
                    "method": sweep_cfg.method,
                    "metric": sweep_metric_for_objective(
                        ctx.config.optimization.objective.name
                    ),
                    "parameters": dict(sweep_cfg.parameters),
                }
                if sweep_cfg.early_terminate:
                    sweep_definition["early_terminate"] = dict(
                        sweep_cfg.early_terminate
                    )
                sweep_id = wandb.sweep(
                    sweep_definition,
                    project=wandb_cfg.project,
                    entity=wandb_cfg.entity,
                )
                logger.info(
                    f"Created W&B sweep {sweep_id}", category=LogCategory.TRAINING
                )
            ctx.paths.sweep_id_file.write_text(sweep_id, encoding="utf-8")

            def _trial_entry() -> None:
                outcome = _run_trial(ctx, wandb_cfg=wandb_cfg)
                outcomes.append(outcome)

            wandb.agent(
                sweep_id,
                function=_trial_entry,
                project=wandb_cfg.project,
                entity=wandb_cfg.entity,
                count=sweep_cfg.count,
            )

        duration = time.time() - start

        succeeded = [o for o in outcomes if o.status == "succeeded"]
        objective_name = ctx.config.optimization.objective.name
        if objective_name == "mse_mean":
            best = (
                min(
                    succeeded,
                    key=lambda o: (
                        o.objective_score
                        if o.objective_score is not None
                        else float("inf")
                    ),
                )
                if succeeded
                else None
            )
        else:
            best = (
                max(
                    succeeded,
                    key=lambda o: (
                        o.objective_score
                        if o.objective_score is not None
                        else float("-inf")
                    ),
                )
                if succeeded
                else None
            )
        logger.info(
            f"MLP {'fixed' if is_fixed_run else 'sweep'} complete: "
            f"{len(succeeded)}/{len(outcomes)} trials succeeded in {duration:.1f}s.",
            category=LogCategory.TRAINING,
        )
        return SurrogateResult(
            backend=self.name,
            trials=outcomes,
            best_trial_id=best.trial_id if best else None,
            total_duration_s=duration,
        )


# ---------------------------------------------------------------------------
# Single trial — runs inside `wandb.agent`
# ---------------------------------------------------------------------------


def _run_trial(
    ctx: SurrogateContext,
    *,
    wandb_cfg,
    extra_tags: list[str] | None = None,
    group: str | None = None,
) -> TrialOutcome:
    logger = log()
    pipeline_cfg: PipelineConfig = ctx.config
    defaults = pipeline_cfg.optimization.model_defaults
    payload: DatasetPayload = ctx.dataset_payload

    run = wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        mode=wandb_cfg.mode,
        dir=str(ctx.paths.root),
        tags=list(wandb_cfg.tags)
        + (extra_tags if extra_tags is not None else ["sweep-trial"]),
        group=group,
        reinit=True,
    )
    trial_dir = ctx.paths.trial_dir(run.id)
    trial_dir.mkdir(parents=True, exist_ok=True)

    try:
        sweep_sample = dict(run.config) if run.config else {}
        hp = _TrialHParams.merge(defaults, sweep_sample)
        (trial_dir / "hparams.json").write_text(
            json.dumps(asdict(hp), indent=2), encoding="utf-8"
        )

        run.summary["trial/dir"] = str(trial_dir)
        run.summary["trial/shader_id"] = pipeline_cfg.shader_id
        run.summary["trial/target_function"] = pipeline_cfg.target_function

        logger.info(
            f"[trial {run.id}] hl={hp.hidden_layers} hw={hp.hidden_width} "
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
        early_stopping = PatienceEarlyStopping(
            patience=hp.early_stopping.patience,
            min_delta=hp.early_stopping.min_delta,
        )
        batch_provider = InMemoryDatasetBatchProvider(
            device=ctx.device,
            training_buffer=payload.train_buffer,
            validation_buffer=payload.validation_buffer,
        )

        train_result = train_model(
            model=model,
            device=ctx.device,
            run=run,
            batch_provider=batch_provider,
            learning_rate_scheduler=scheduler,
            early_stopping_criteria=early_stopping,
            loss_name=_loss_name(hp.loss, payload.fan_out),
            config=train_cfg,
        )
        run.summary["train/finish_reason"] = train_result.finish_reason
        run.summary["train/iterations"] = train_result.iterations_completed
        run.summary["train/duration_s"] = train_result.total_duration_s
        run.summary["train/final_train_loss"] = train_result.final_train_loss
        run.summary["train/final_validation_loss"] = train_result.final_validation_loss

        # Serialise weights and produce a per-trial inference shader.
        trial_infer_path, inference_model = _serialise_inference(
            device=ctx.device,
            model=model,
            trial_id=run.id,
            trial_dir=trial_dir,
            base_infer_path=ctx.inference_shader_path,
            shaders_dir=ctx.paths.shaders,
        )

        def _attach(renderer: FragmentRenderer) -> None:
            renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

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
            eval_run_name=run.id,
        )

        objective = pipeline_cfg.optimization.objective
        efficiency_score = compute_efficiency_score(
            mse_mean=float(eval_result.mse_mean),
            speedup_ratio=float(eval_result.speedup_ratio),
            objective_name=objective.name,
            k=objective.k,
        )
        if objective.name != "mse_mean":
            run.summary[f"eval/efficiency/{objective.name}"] = efficiency_score

        run.summary["eval/mse_mean"] = float(eval_result.mse_mean)
        run.summary["eval/mse_std"] = float(eval_result.mse_std)
        run.summary["eval/speedup_ratio"] = float(eval_result.speedup_ratio)
        run.summary["perf/reference/time_ms_mean"] = float(
            eval_result.reference_time_ms_mean
        )
        run.summary["perf/inference/time_ms_mean"] = float(
            eval_result.inference_time_ms_mean
        )
        run.summary["status"] = "succeeded"
        outcome = TrialOutcome(
            trial_id=run.id,
            status="succeeded",
            mse_mean=float(eval_result.mse_mean),
            speedup_ratio_mean=float(eval_result.speedup_ratio),
            objective_score=efficiency_score,
            extra={"finish_reason": train_result.finish_reason},
        )
        logger.info(
            f"[trial {run.id}] succeeded — mse_mean={outcome.mse_mean:.6g}",
            category=LogCategory.TRAINING,
        )
        return outcome

    except (TrialFailure, Exception) as exc:  # noqa: BLE001 - intentional broad catch
        if isinstance(exc, KeyboardInterrupt):
            raise  # never swallow ^C
        message = f"{type(exc).__name__}: {exc}"
        logger.error(
            f"[trial {run.id}] FAILED — {message}",
            category=LogCategory.COMPILATION,
        )
        run.summary["status"] = "failed"
        run.summary["error"] = message
        (trial_dir / "error.txt").write_text(message, encoding="utf-8")
        return TrialOutcome(
            trial_id=run.id,
            status="failed",
            mse_mean=None,
            extra={"error": message},
        )
    finally:
        run.finish()
