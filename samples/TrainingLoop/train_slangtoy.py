from __future__ import annotations

import argparse
import json
from pathlib import Path

import slangpy as spy
import wandb

from adapter.NeuralAttachment import NeuralAttachment
from common import create_spy_device, save_framebuffer_to_image
from rtxns.NeuralModules import InferenceModule
from rtxns.NeuralModules import (
    FrequencyEncoding,
    LeakyReLUAct,
    ModuleChain,
    SigmoidAct,
    TrainableMLP,
)
from shader_cfg.ShaderConfig import load_shader_config
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from training_loop.evaluation import evaluate_renderer_pair
from training_loop.metrics import MSETextureMetricGPU
from training_loop.sampling import TimeUniformSampler
from training_loop.dataset import DatasetCollectionConfig, collect_dataset
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.training import (
    ConstantLearningRateScheduler,
    PatienceEarlyStopping,
    TrainingLoopConfig,
    train_model,
)


def _require_file(path: Path, purpose: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    return path


def _write_inference_header(
    *, output_path: Path, inference_model: InferenceModule
) -> None:
    defines = [
        ("MODEL_TYPE", f"{inference_model.inference_type_name}"),
        ("MODEL_INITIALIZER", f"{inference_model.get_initializer()}"),
        ("VECTOR_FORMAT", inference_model.elem_name),
    ]
    with output_path.open("w", encoding="utf-8") as file:
        for key, value in defines:
            file.write(f"#define {key} {value}\n")


def _log_render_artifact(
    *, run: wandb.Run, artifact_base_name: str, image_paths: list[Path]
) -> None:
    artifact = wandb.Artifact(name=f"{artifact_base_name}-{run.id}", type="renderings")
    for image_path in image_paths:
        artifact.add_file(str(image_path), name=image_path.name)
    run.log_artifact(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a neural surrogate for a converted Shadertoy using custom "
            "renderpass_0_collect.slang and renderpass_0_infer.slang shaders."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("slangtoys/Xds3zN/shader.json"),
        help="Path to Shadertoy shader.json",
    )
    parser.add_argument("--width", type=int, default=256, help="Render width")
    parser.add_argument("--height", type=int, default=256, help="Render height")
    parser.add_argument(
        "--train-time-interval",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        default=(0.0, 0.0),
        help="Uniform iTime sampling range for training data collection",
    )
    parser.add_argument(
        "--eval-time",
        type=float,
        default=0.0,
        help="Fixed iTime value used for final still renders and evaluation sampling",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=1000000,
        help="Maximum training iterations",
    )
    parser.add_argument(
        "--eval-frames", type=int, default=100, help="Number of evaluation frames"
    )
    parser.add_argument(
        "--project", type=str, default="ma-lsfss", help="W&B project name"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "train_slangtoy",
        help="Directory for model and rendered outputs",
    )
    args = parser.parse_args()

    config_path = _require_file(args.config, "shader config")
    config = load_shader_config(config_path)
    shader_dir = config_path.parent

    reference_shader_path = _require_file(
        config.get_slang_path(config.get_image_pass_index()),
        "reference Slang shader",
    )
    collect_shader_path = _require_file(
        shader_dir / "renderpass_0_collect.slang",
        "training collection shader (renderpass_0_collect.slang)",
    )
    infer_shader_path = _require_file(
        shader_dir / "renderpass_0_infer.slang",
        "inference shader (renderpass_0_infer.slang)",
    )

    output_dir = args.output_dir / config.shader_id
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(
        include_paths=[shader_dir, Path(__file__).parent],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    collect_renderer = create_renderer_from_config(
        device=device,
        config=config,
        width=args.width,
        height=args.height,
        pass_index=config.get_image_pass_index(),
        slang_path_override=collect_shader_path,
    )
    reference_renderer = create_renderer_from_config(
        device=device,
        config=config,
        width=args.width,
        height=args.height,
        pass_index=config.get_image_pass_index(),
        slang_path_override=reference_shader_path,
    )
    inference_renderer = create_renderer_from_config(
        device=device,
        config=config,
        width=args.width,
        height=args.height,
        pass_index=config.get_image_pass_index(),
        slang_path_override=infer_shader_path,
    )

    model_input_width = 2
    model_encoding_num_frequencies = 3
    model_hidden_layers = 4
    model_hidden_width = 32
    model_output_width = 3
    learning_rate = 0.005

    encoding = FrequencyEncoding(
        spy.DataType.float16,
        model_input_width,
        model_encoding_num_frequencies,
    )
    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=model_hidden_layers,
        input_width=encoding.fan_out,
        hidden_width=model_hidden_width,
        output_width=model_output_width,
        hidden_act=LeakyReLUAct(),
        output_act=SigmoidAct(),
    )
    model = ModuleChain(encoding, mlp)

    training_config = TrainingLoopConfig(
        batch_size=128 * 128,
        max_iterations=args.max_iterations,
        grad_scale=128.0,
        random_seed=7,
    )
    dataset_config = DatasetCollectionConfig(
        sample_shape=(model.fan_in + model.fan_out,),
        train_samples=128 * 128 * 500,
        validation_samples=128 * 128,
        buffer_name_prefix="tb",
        random_seed=7,
        max_collection_renders=20_000,
        log_dataset_artifact=True,
    )
    learning_rate_scheduler = ConstantLearningRateScheduler(learning_rate=learning_rate)
    early_stopping = PatienceEarlyStopping(patience=8, min_delta=1e-5)

    train_sampler = TimeUniformSampler(
        resolution=(
            float(collect_renderer.width),
            float(collect_renderer.height),
            1.0,
        ),
        time_interval=(
            float(args.train_time_interval[0]),
            float(args.train_time_interval[1]),
        ),
    )

    loss_name = f"rtxns::mlp::L2<float, {model.fan_out}>"

    with wandb.init(
        project=args.project,
        mode="offline",
        tags=["sample", "training-loop", "train-slangtoy"],
    ) as training_run:
        collected_dataset = collect_dataset(
            device=device,
            run=training_run,
            renderer=collect_renderer,
            uniform_sampling_strategy=train_sampler,
            config=dataset_config,
        )
        batch_provider = InMemoryDatasetBatchProvider(
            device=device,
            training_buffer=collected_dataset.train_buffer,
            validation_buffer=collected_dataset.validation_buffer,
        )
        train_result = train_model(
            model=model,
            device=device,
            run=training_run,
            batch_provider=batch_provider,
            learning_rate_scheduler=learning_rate_scheduler,
            early_stopping_criteria=early_stopping,
            loss_name=loss_name,
            config=training_config,
        )
        training_run.summary["train/config/shader_id"] = config.shader_id
        training_run.summary["train/config/shader_name"] = config.shader_name
        training_run.summary["train/config/reference_shader_path"] = str(
            reference_shader_path.resolve()
        )
        training_run.summary["train/config/collect_shader_path"] = str(
            collect_shader_path.resolve()
        )
        training_run.summary["train/config/model_input_dim"] = model.fan_in
        training_run.summary["train/config/model_output_dim"] = model.fan_out
        training_run.summary["train/config/model_hidden_layers"] = model_hidden_layers
        training_run.summary["train/config/model_hidden_width"] = model_hidden_width
        training_run.summary["train/config/encoding_input_width"] = model_input_width
        training_run.summary["train/config/encoding_num_frequencies"] = (
            model_encoding_num_frequencies
        )
        training_run.summary["train/config/learning_rate"] = learning_rate
        training_run.summary["train/config/train_samples"] = (
            dataset_config.train_samples
        )
        training_run.summary["train/config/validation_samples"] = (
            dataset_config.validation_samples
        )
        training_run.summary["dataset/collection/config/max_collection_renders"] = (
            dataset_config.max_collection_renders
        )

        print(f"Training finished: {train_result.finish_reason}")
        print(f"Epochs: {train_result.epochs_completed}")
        print(f"Iterations: {train_result.iterations_completed}")
        print(f"Final training loss: {train_result.final_train_loss:.6f}")
        print(f"Final validation loss: {train_result.final_validation_loss:.6f}")
        print(f"Duration (s): {train_result.total_duration_s:.3f}")

    model_dict = model.serialize()
    model_json_path = output_dir / f"{config.shader_id}-weights.json"
    with model_json_path.open("w", encoding="utf-8") as file:
        json.dump(model_dict, file, indent=4)
    print(f"Saved trained model weights to: {model_json_path}")

    inference_model = InferenceModule(device, model_dict)
    initializer_header = shader_dir / "model_initializer_autogen.h"
    _write_inference_header(
        output_path=initializer_header, inference_model=inference_model
    )
    print(f"Saved inference initializer header to: {initializer_header}")

    inference_renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

    render_sampler = TimeUniformSampler(
        resolution=(
            float(reference_renderer.width),
            float(reference_renderer.height),
            1.0,
        ),
        time_interval=(float(args.eval_time), float(args.eval_time)),
        random_seed=17,
    )
    still_uniforms = render_sampler.sample_uniforms(
        phase="inference", epoch=0, render_index=0
    )
    reference_image_path = output_dir / f"{config.shader_id}-reference.png"
    inference_image_path = output_dir / f"{config.shader_id}-inference.png"
    save_framebuffer_to_image(
        reference_renderer.render(still_uniforms), reference_image_path
    )
    save_framebuffer_to_image(
        inference_renderer.render(still_uniforms), inference_image_path
    )

    eval_sampler = TimeUniformSampler(
        resolution=(
            float(reference_renderer.width),
            float(reference_renderer.height),
            1.0,
        ),
        time_interval=(float(args.eval_time), float(args.eval_time)),
        random_seed=23,
    )
    eval_metric = MSETextureMetricGPU(device=device)

    with wandb.init(
        project=args.project,
        mode="offline",
        tags=["sample", "training-loop", "train-slangtoy", "evaluation"],
    ) as eval_run:
        _log_render_artifact(
            run=eval_run,
            artifact_base_name=f"{config.shader_id}-final-renders",
            image_paths=[reference_image_path, inference_image_path],
        )
        eval_run.summary["eval/reference_image_path"] = str(
            reference_image_path.resolve()
        )
        eval_run.summary["eval/inference_image_path"] = str(
            inference_image_path.resolve()
        )
        eval_run.summary["eval/reference_shader_path"] = str(
            reference_shader_path.resolve()
        )
        eval_run.summary["eval/inference_shader_path"] = str(
            infer_shader_path.resolve()
        )

        eval_result = evaluate_renderer_pair(
            reference_renderer=reference_renderer,
            inference_renderer=inference_renderer,
            metric=eval_metric,
            uniform_sampling_strategy=eval_sampler,
            num_frames=args.eval_frames,
            run=eval_run,
            device=device,
        )

    print(f"Reference shader: {reference_shader_path}")
    print(f"Collection shader: {collect_shader_path}")
    print(f"Inference shader: {infer_shader_path}")
    print(f"Final reference image: {reference_image_path}")
    print(f"Final inference image: {inference_image_path}")
    print(f"Evaluation metric: {eval_result.metric_name}")
    print(f"Frames: {eval_result.num_frames}")
    print(f"Mean error: {eval_result.error_mean:.8f}")
    print(
        "Mean render time (ms): "
        f"reference={eval_result.reference_render_time_ms_mean:.4f}, "
        f"inference={eval_result.inference_render_time_ms_mean:.4f}"
    )
    print(
        "Mean wall time (ms): "
        f"reference={eval_result.reference_wall_time_ms_mean:.4f}, "
        f"inference={eval_result.inference_wall_time_ms_mean:.4f}"
    )
    if eval_result.reference_gpu_time_ms_mean is not None:
        print(
            "Mean GPU time (ms): "
            f"reference={eval_result.reference_gpu_time_ms_mean:.4f}, "
            f"inference={eval_result.inference_gpu_time_ms_mean:.4f}"
        )
    print(f"Mean speedup (reference/inference): {eval_result.speedup_ratio_mean:.4f}x")
    print(f"Evaluation duration (s): {eval_result.total_duration_s:.3f}")


if __name__ == "__main__":
    main()
