"""Backend-agnostic evaluation step.

Builds reference + inference renderers from the same shader config and
delegates to :func:`training_loop.evaluation.evaluate_renderer_pair`.
The renderer factory is supplied by the backend so MLP/PySR/LUT can each
attach their own resources.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import slangpy as spy
import wandb

from common import save_framebuffer_to_image
from common.Logger import LogCategory
from renderer.Renderer import FragmentRenderer
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import EvaluationResult, evaluate_renderer_pair
from training_loop.metrics import MSETextureMetric, MSETextureMetricGPU, TextureMetric
from training_loop.sampling import TimeUniformSampler

from .config import EvaluationConfig, RenderConfig
from .errors import PipelineError
from .runtime import log


# Sentinel: backend gets the bare renderer and wires its inference resources.
InferenceRendererBuilder = Callable[[FragmentRenderer], None]


def _build_metric(name: str, device: spy.Device) -> TextureMetric:
    if name == "mse_gpu":
        return MSETextureMetricGPU(device=device)
    if name == "mse_cpu":
        return MSETextureMetric()
    raise PipelineError(f"Unknown evaluation metric '{name}'.")


def _save_eval_report(result: EvaluationResult, path: Path) -> None:
    payload = asdict(result)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_evaluation(
    *,
    device: spy.Device,
    shader_config: ShaderConfig,
    canonical_shader_path: Path,
    inference_shader_path: Path,
    render: RenderConfig,
    eval_config: EvaluationConfig,
    attach_inference: InferenceRendererBuilder,
    output_dir: Path,
    wandb_run: wandb.Run | None,
    eval_run_name: str,
) -> EvaluationResult:
    """Render reference vs. inference and compute frame-wise metric.

    The backend supplies ``attach_inference`` to wire its model/resources
    onto the inference renderer right before evaluation begins.
    """
    logger = log()

    reference_renderer = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=render.width,
        height=render.height,
        slang_path_override=canonical_shader_path,
    )
    inference_renderer = create_renderer_from_config(
        device=device,
        config=shader_config,
        width=render.width,
        height=render.height,
        slang_path_override=inference_shader_path,
    )
    attach_inference(inference_renderer)

    sampler = TimeUniformSampler(
        resolution=(
            float(reference_renderer.width),
            float(reference_renderer.height),
            1.0,
        ),
        time_interval=eval_config.time_interval,
        random_seed=eval_config.random_seed,
    )
    metric = _build_metric(eval_config.metric, device)

    if eval_config.save_reference_image or eval_config.save_inference_image:
        still_uniforms = sampler.sample_uniforms(
            phase="inference", epoch=0, render_index=0
        )
        if eval_config.save_reference_image:
            save_framebuffer_to_image(
                reference_renderer.render(still_uniforms),
                str(output_dir / "reference.png"),
            )
        if eval_config.save_inference_image:
            save_framebuffer_to_image(
                inference_renderer.render(still_uniforms),
                str(output_dir / "inference.png"),
            )

    if eval_config.warmup_frames > 0:
        logger.info(
            f"Running {eval_config.warmup_frames} warmup frame(s) to stabilise GPU clock.",
            category=LogCategory.EVALUATION,
        )
        warmup_uniforms = sampler.sample_uniforms(
            phase="warmup", epoch=0, render_index=0
        )
        for _ in range(eval_config.warmup_frames):
            reference_renderer.render(warmup_uniforms)
            inference_renderer.render(warmup_uniforms)
        device.wait()

    logger.info(
        f"Evaluating '{eval_run_name}' over {eval_config.num_frames} frame(s).",
        category=LogCategory.EVALUATION,
    )

    if wandb_run is None:
        # evaluate_renderer_pair requires a run; create a transient one.
        raise PipelineError(
            "run_evaluation needs an active wandb run "
            "(pass wandb_run=run from the trial)."
        )

    result = evaluate_renderer_pair(
        reference_renderer=reference_renderer,
        inference_renderer=inference_renderer,
        metric=metric,
        uniform_sampling_strategy=sampler,
        num_frames=eval_config.num_frames,
        run=wandb_run,
        device=device,
    )
    _save_eval_report(result, output_dir / "eval_report.json")
    logger.info(
        f"  error_mean={result.error_mean:.6g}  "
        f"speedup={result.speedup_ratio_mean:.3f}x",
        category=LogCategory.EVALUATION,
    )
    return result
