from pathlib import Path

import slangpy as spy
import wandb

from common.DeviceUtils import create_spy_device
from renderer.Renderer import FragmentRenderer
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


def main() -> None:
    sample_dir = Path(__file__).parent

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


if __name__ == "__main__":
    main()
