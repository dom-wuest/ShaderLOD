import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import slangpy as spy
import wandb

from adapter.NeuralAttachment import NeuralAttachment
from common import create_spy_device, save_framebuffer_to_image
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule, NoneAct
from rtxns.NeuralModules import (
    LeakyReLUAct,
    TrainableMLP,
)
from shader_cfg.ShaderConfig import ShaderConfig
from shader_parsing import ShaderParser, ShaderVariantGenerator, CallGraph
from training_loop.evaluation import evaluate_renderer_pair
from training_loop.metrics import MSETextureMetricGPU
from training_loop.sampling import TimeUniformSampler
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.dataset import (
    DatasetCollectionConfig,
    collect_dataset,
)
from training_loop.training import (
    ConstantLearningRateScheduler,
    PatienceEarlyStopping,
    TrainingLoopConfig,
    train_model,
)
from visualization import CompareViewApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a surrogate model for a SlangToy shader subroutine."
    )
    parser.add_argument(
        "--shader-id",
        default="Xds3zN",
        help="SlangToy shader ID (default: Xds3zN).",
    )
    parser.add_argument(
        "--target-function",
        default="sdSphere",
        help="Function in the shader to replace with surrogate inference.",
    )
    parser.add_argument(
        "--transitive-globals",
        action="store_true",
        default=False,
        help="Include globals read by transitive callees as extra MLP inputs.",
    )
    return parser.parse_args()


def _build_dataset_meta(shader_id: str, target) -> dict:
    """Serialize FunctionInfo into a JSON-serialisable metadata dict."""
    col = 0
    inputs = []
    for p in target.input_params:
        inputs.append(
            {
                "name": p.name,
                "type": p.type_name,
                "float_count": p.float_count,
                "column_start": col,
            }
        )
        col += p.float_count
    for p in target.pc_extra_inputs:
        inputs.append(
            {
                "name": p.name,
                "type": p.type_name,
                "float_count": p.float_count,
                "column_start": col,
            }
        )
        col += p.float_count

    outputs = []
    ret_count = target.total_output_floats - sum(
        p.float_count for p in target.output_params
    )
    if ret_count > 0:
        outputs.append(
            {
                "name": "return_value",
                "type": target.return_type,
                "is_return_value": True,
                "float_count": ret_count,
                "column_start": col,
            }
        )
        col += ret_count
    for p in target.output_params:
        outputs.append(
            {
                "name": p.name,
                "type": p.type_name,
                "is_return_value": False,
                "float_count": p.float_count,
                "column_start": col,
            }
        )
        col += p.float_count

    return {
        "shader_id": shader_id,
        "function_name": target.name,
        "signature": target.signature(),
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> None:
    args = parse_args()
    sample_dir = Path(__file__).parent
    output_root = sample_dir.parent.parent / "output"
    output_root.mkdir(exist_ok=True)

    shader_id = args.shader_id
    target_function = args.target_function
    run_id = f"{shader_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_output_dir = output_root / run_id
    run_output_dir.mkdir(parents=True, exist_ok=False)

    canonical_cfg = ShaderConfig.load(f"slangtoys/{shader_id}/shader.json")
    canonical_shader_path = canonical_cfg.get_slang_path()

    device = create_spy_device(
        include_paths=[sample_dir, run_output_dir],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    parser = ShaderParser(device, canonical_shader_path)
    target = parser.get_function_info(target_function)
    if target is None:
        raise ValueError(
            f"Function '{target_function}' not found in shader {canonical_shader_path}."
        )
    if not target.is_float_only:
        raise ValueError(
            f"Function '{target_function}' is not float-only and cannot be used for surrogate generation."
        )

    call_graph: CallGraph | None = None
    if args.transitive_globals:
        call_graph = parser.analyze_transitive_dependencies(target_function)
        if call_graph is not None:
            target = call_graph.enrich_target()
            extra = (
                target.total_input_floats
                - parser.get_function_info(target_function).total_input_floats
            )
            print(
                f"Transitive globals enabled: +{extra} extra input float(s) from callees."
            )
        else:
            print(
                "Warning: could not build call graph; falling back to direct globals only."
            )

    generator = ShaderVariantGenerator()
    data_collection_shader_path = run_output_dir / f"{shader_id}_data_collection.slang"
    inference_shader_path = run_output_dir / f"{shader_id}_inference.slang"
    generator.generate_data_collection(
        canonical_shader_path,
        target,
        data_collection_shader_path,
    )
    generator.generate_inference(
        canonical_shader_path,
        target,
        inference_shader_path,
    )

    dataset_path = run_output_dir / "dataset.npz"

    print(f"Run ID: {run_id}")
    print(f"Run output directory: {run_output_dir}")
    print(f"Canonical shader: {canonical_shader_path}")
    print(f"Target function: {target_function}")
    print(f"Generated data-collection shader: {data_collection_shader_path}")
    print(f"Generated inference shader: {inference_shader_path}")

    input_width = target.total_input_floats
    output_width = target.total_output_floats
    if input_width <= 0 or output_width <= 0:
        raise ValueError(
            f"Invalid target tensor widths for '{target_function}': input={input_width}, output={output_width}."
        )
    print(
        f"Model shape inferred from target: fan_in={input_width}, fan_out={output_width}"
    )

    renderer = FragmentRenderer(
        device=device,
        slang_path=data_collection_shader_path,
        width=256,
        height=256,
    )

    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=1,
        input_width=input_width,
        hidden_width=32,
        output_width=output_width,
        hidden_act=LeakyReLUAct(),
        output_act=NoneAct(),
    )
    model = mlp

    loop_config = TrainingLoopConfig(
        batch_size=4096,
        max_iterations=3_000_000,
        grad_scale=128.0,
        random_seed=7,
    )
    dataset_config = DatasetCollectionConfig(
        sample_shape=(model.fan_in + model.fan_out,),
        train_samples=256 * 256 * 100,  # full image
        validation_samples=2048 * 10,
        buffer_name_prefix="tb",
        random_seed=7,
        max_collection_renders=1024,
        log_dataset_artifact=True,
    )

    TIME_INTERVAL = (38.0, 38.0)  # seconds
    TIME_INTERVAL = (0.0, 0.0)
    learning_rate_scheduler = ConstantLearningRateScheduler(learning_rate=0.0005)
    uniform_sampler = TimeUniformSampler(
        resolution=(float(renderer.width), float(renderer.height), 1.0),
        time_interval=TIME_INTERVAL,
    )
    early_stopping = PatienceEarlyStopping(patience=18, min_delta=1e-7)

    loss_name = f"rtxns::mlp::L2Relative<float, {model.fan_out}>"

    framebuffer = renderer.render(
        uniform_sampler.sample_uniforms(phase="test", epoch=0, render_index=1)
    )
    device.wait_for_idle()  # Ensure rendering is complete before starting training
    bitmap = framebuffer.to_bitmap()
    bitmap.vflip()
    bitmap.convert(
        spy.Bitmap.PixelFormat.rgb,
        spy.Bitmap.ComponentType.uint8,
        srgb_gamma=False,
    ).write((run_output_dir / "output.png").as_posix())

    with wandb.init(
        project="ma-lsfss",
        mode="online",
        dir=(run_output_dir / "wandb").as_posix(),
        name=run_id,
        tags=["sample", "training-loop"],
    ) as run:
        collected_dataset = collect_dataset(
            device=device,
            run=run,
            renderer=renderer,
            uniform_sampling_strategy=uniform_sampler,
            config=dataset_config,
        )
        np.savez_compressed(
            dataset_path,
            train=collected_dataset.train_buffer.get_data(),
            validation=collected_dataset.validation_buffer.get_data(),
        )
        print(f"Dataset saved to {dataset_path}")
        meta_path = run_output_dir / "dataset_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(_build_dataset_meta(shader_id, target), f, indent=2)
        print(f"Dataset metadata saved to {meta_path}")

        batch_provider = InMemoryDatasetBatchProvider(
            device=device,
            training_buffer=collected_dataset.train_buffer,
            validation_buffer=collected_dataset.validation_buffer,
        )
        result = train_model(
            model=model,
            device=device,
            run=run,
            batch_provider=batch_provider,
            learning_rate_scheduler=learning_rate_scheduler,
            early_stopping_criteria=early_stopping,
            loss_name=loss_name,
            config=loop_config,
        )

        print(f"Training finished: {result.finish_reason}")
        print(f"Epochs: {result.epochs_completed}")
        print(f"Iterations: {result.iterations_completed}")
        print(f"Final training loss: {result.final_train_loss:.6f}")
        print(f"Final validation loss: {result.final_validation_loss:.6f}")
        print(f"Duration (s): {result.total_duration_s:.3f}")

    model_dict = model.serialize()
    model_json_path = run_output_dir / "TrainingLoop-weights.json"
    with open(model_json_path, "w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=4)
    print(f"Saved trained model weights to: {model_json_path}")

    inference_model = InferenceModule(device, model_dict)
    defines = [
        ("MODEL_TYPE", f"{inference_model.inference_type_name}"),
        ("MODEL_INITIALIZER", f"{inference_model.get_initializer()}"),
        ("VECTOR_FORMAT", inference_model.elem_name),
    ]
    initializer_header = run_output_dir / "model_initializer_autogen.h"
    with open(initializer_header, "w", encoding="utf-8") as f:
        for key, value in defines:
            f.write(f"#define {key} {value}\n")
    print(f"Saved inference initializer header to: {initializer_header}")

    reference_renderer = FragmentRenderer(
        device=device,
        slang_path=canonical_shader_path,
        width=256,
        height=256,
    )

    inference_renderer = FragmentRenderer(
        device=device,
        slang_path=inference_shader_path,
        width=256,
        height=256,
    )
    inference_renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

    result_uniforms = uniform_sampler.sample_uniforms(
        phase="inference", epoch=0, render_index=0
    )
    save_framebuffer_to_image(
        reference_renderer.render(result_uniforms),
        (run_output_dir / "reference.png").as_posix(),
    )
    save_framebuffer_to_image(
        inference_renderer.render(result_uniforms),
        (run_output_dir / "inference.png").as_posix(),
    )

    eval_sampler = TimeUniformSampler(
        resolution=(
            float(reference_renderer.width),
            float(reference_renderer.height),
            1.0,
        ),
        time_interval=TIME_INTERVAL,
        random_seed=17,
    )
    eval_metric_gpu = MSETextureMetricGPU(device=device)

    print("Starting evaluation of trained model against reference renderer...")
    with wandb.init(
        project="ma-lsfss",
        mode="offline",
        dir=(run_output_dir / "wandb_eval").as_posix(),
        name=f"{run_id}_eval",
        tags=["sample", "training-loop", "evaluation"],
    ) as eval_run:
        eval_result = evaluate_renderer_pair(
            reference_renderer=reference_renderer,
            inference_renderer=inference_renderer,
            metric=eval_metric_gpu,
            uniform_sampling_strategy=eval_sampler,
            num_frames=100,
            run=eval_run,
            device=device,
        )

    print(f"Evaluation metric: {eval_result.metric_name}")
    print(f"Frames: {eval_result.num_frames}")
    print(f"Mean error: {eval_result.error_mean:.8f}")
    print(
        "Mean render time (ms): "
        f"reference={eval_result.reference_render_time_ms_mean:.4f}, "
        f"inference={eval_result.inference_render_time_ms_mean:.4f}"
    )
    print(f"Mean speedup (reference/inference): {eval_result.speedup_ratio_mean:.4f}x")
    print(f"Evaluation duration (s): {eval_result.total_duration_s:.3f}")
    print(f"All run artifacts written to: {run_output_dir}")

    window = spy.Window(width=1280, height=720, resizable=True)
    app = CompareViewApp(
        device,
        window,
        reference_renderer=reference_renderer,
        mlp_renderer=inference_renderer,
        title_pattern="TrainingLoop Compare - {}",
    )
    app.run()


if __name__ == "__main__":
    main()
