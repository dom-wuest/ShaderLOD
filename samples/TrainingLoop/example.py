import json
from pathlib import Path

import slangpy as spy
import wandb

from adapter.NeuralAttachment import NeuralAttachment
from common.DeviceUtils import create_spy_device
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule
from rtxns.NeuralModules import (
    FrequencyEncoding,
    LeakyReLUAct,
    ModuleChain,
    SigmoidAct,
    TrainableMLP,
)
from training_loop.training import (
    ConstantLearningRateScheduler,
    PatienceEarlyStopping,
    TimeUniformSampler,
    TrainingLoopConfig,
    train_model,
)
from visualization import COMPARE_VIEW_SHADER_PATH, CompareViewApp, TextureBindingAttachment


def main() -> None:
    sample_dir = Path(__file__).parent
    output_dir = sample_dir.parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    device = create_spy_device(
        __file__,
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
        batch_size=2048,
        samples_per_epoch=32768,
        max_iterations=300,
        validation_samples=2048,
        training_buffer_name_prefix="tb",
        grad_scale=128.0,
        random_seed=7,
        log_initial_dataset_artifact=True,
    )

    learning_rate_scheduler = ConstantLearningRateScheduler(learning_rate=0.003)
    uniform_sampler = TimeUniformSampler(
        resolution=(renderer.width, renderer.height),
        time_step=1.0 / 120.0,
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
        result = train_model(
            model=model,
            device=device,
            run=run,
            renderer=renderer,
            learning_rate_scheduler=learning_rate_scheduler,
            uniform_sampling_strategy=uniform_sampler,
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

    window = spy.Window(width=1280, height=720, resizable=True)

    reference_renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "reference_view.slang",
        width=window.width,
        height=window.height,
    )

    inference_renderer = FragmentRenderer(
        device=device,
        slang_path=sample_dir / "inference_view.slang",
        width=window.width,
        height=window.height,
    )
    inference_renderer.attach(NeuralAttachment(inference_model, buffer_name="weights"))

    sampler = device.create_sampler(
        min_filter=spy.TextureFilteringMode.linear,
        mag_filter=spy.TextureFilteringMode.linear,
    )

    compare_renderer = FragmentRenderer(
        device=device,
        slang_path=COMPARE_VIEW_SHADER_PATH,
        width=window.width,
        height=window.height,
    )
    compare_renderer.attach(
        TextureBindingAttachment(
            reference_renderer.render_texture,
            texture_field="sourceA",
            sampler_field="sourceA_sampler",
            sampler=sampler,
        )
    )
    compare_renderer.attach(
        TextureBindingAttachment(
            inference_renderer.render_texture,
            texture_field="sourceB",
            sampler_field="sourceB_sampler",
            sampler=sampler,
        )
    )

    app = CompareViewApp(
        device,
        window,
        reference_renderer=reference_renderer,
        mlp_renderer=inference_renderer,
        composite_renderer=compare_renderer,
        title_pattern="TrainingLoop Compare - {}",
    )
    app.run()


if __name__ == "__main__":
    main()
