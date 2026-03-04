import json
from pathlib import Path

import slangpy as spy
import wandb

from adapter.NeuralAttachment import NeuralAttachment
from common import create_spy_device, save_framebuffer_to_image
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule
from rtxns.NeuralModules import (
    FrequencyEncoding,
    LeakyReLUAct,
    ModuleChain,
    SigmoidAct,
    TrainableMLP,
)
from training_loop.evaluation import evaluate_renderer_pair
from training_loop.metrics import MSETextureMetricGPU
from training_loop.sampling import TimeUniformSampler
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.dataset import DatasetCollectionConfig, collect_dataset
from training_loop.training import (
    ConstantLearningRateScheduler,
    PatienceEarlyStopping,
    TrainingLoopConfig,
    train_model,
)
from visualization import CompareViewApp


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "data_collection_frag.slang",
        width=256,
        height=256,
    )

    encoding = FrequencyEncoding(spy.DataType.float16, 2, 3)
    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=3,
        input_width=encoding.fan_out,
        hidden_width=32,
        output_width=3,
        hidden_act=LeakyReLUAct(),
        output_act=SigmoidAct(),
    )
    model = ModuleChain(encoding, mlp)

    loop_config = TrainingLoopConfig(
        batch_size=4096,
        max_iterations=30_000,
        grad_scale=128.0,
        random_seed=7,
    )
    dataset_config = DatasetCollectionConfig(
        sample_shape=(model.fan_in + model.fan_out,),
        train_samples=256 * 256,  # full image
        validation_samples=2048,
        buffer_name_prefix="tb",
        random_seed=7,
        max_collection_renders=1024,
        log_dataset_artifact=True,
    )

    learning_rate_scheduler = ConstantLearningRateScheduler(learning_rate=0.003)
    uniform_sampler = TimeUniformSampler(
        resolution=(float(renderer.width), float(renderer.height), 1.0),
        time_interval=(0.0, 0.0),
    )
    early_stopping = PatienceEarlyStopping(patience=8, min_delta=1e-5)

    loss_name = f"rtxns::mlp::L2<float, {model.fan_out}>"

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
    ).write("output.png")

    with wandb.init(
        project="ma-lsfss",
        mode="offline",
        tags=["sample", "training-loop"],
    ) as run:
        collected_dataset = collect_dataset(
            device=device,
            run=run,
            renderer=renderer,
            uniform_sampling_strategy=uniform_sampler,
            config=dataset_config,
        )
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
    model_json_path = output_dir / "TrainingLoop-weights.json"
    with open(model_json_path, "w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=4)
    print(f"Saved trained model weights to: {model_json_path}")

    inference_model = InferenceModule(device, model_dict)
    defines = [
        ("MODEL_TYPE", f"{inference_model.inference_type_name}"),
        ("MODEL_INITIALIZER", f"{inference_model.get_initializer()}"),
        ("VECTOR_FORMAT", inference_model.elem_name),
    ]
    initializer_header = sample_dir / "model_initializer_autogen.h"
    with open(initializer_header, "w", encoding="utf-8") as f:
        for key, value in defines:
            f.write(f"#define {key} {value}\n")
    print(f"Saved inference initializer header to: {initializer_header}")

    reference_renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "reference_view.slang",
        width=256,
        height=256,
    )

    inference_renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "inference_view.slang",
        width=256,
        height=256,
    )
    inference_renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

    result_uniforms = uniform_sampler.sample_uniforms(
        phase="inference", epoch=0, render_index=0
    )
    save_framebuffer_to_image(
        reference_renderer.render(result_uniforms), "reference.png"
    )
    save_framebuffer_to_image(
        inference_renderer.render(result_uniforms), "inference.png"
    )

    eval_sampler = TimeUniformSampler(
        resolution=(
            float(reference_renderer.width),
            float(reference_renderer.height),
            1.0,
        ),
        time_interval=(0.0, 0.0),
        random_seed=17,
    )
    eval_metric_gpu = MSETextureMetricGPU(device=device)

    print("Starting evaluation of trained model against reference renderer...")
    with wandb.init(
        project="ma-lsfss",
        mode="offline",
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
