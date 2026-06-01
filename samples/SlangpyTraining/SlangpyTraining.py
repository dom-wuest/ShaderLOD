#
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import slangpy as spy
from slangpy.experimental.gridarg import grid

import numpy as np
import json
import math
import time
from pathlib import Path
from PIL import Image

from rtxns.NeuralModules import (
    CoopVecModule,
    TrainableMLP,
    FrequencyEncoding,
    ModuleChain,
)
from rtxns.NeuralModules import (
    NoneAct,
    ReLUAct,
    LeakyReLUAct,
    SigmoidAct,
)

from common.DeviceUtils import create_spy_device
from common.GpuProfiler import COLOR_TRAIN, GpuProfiler, aggregate_region_means


def training_main():
    SAMPLE_DIR = Path(__file__).parent
    OUTPUT_DIR = SAMPLE_DIR.parent.parent / "output"

    # create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Create device, the function automatically detects which modules are
    # imported and adds their shader directories to the include path
    device = create_spy_device(
        include_paths=[SAMPLE_DIR],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    # Create a simple MLP with 3 hidden layers and ReLU activations.
    # This is our "base" model that we will compare against as we make adjustments to the architecture.
    basic_mlp = TrainableMLP(
        device,
        spy.DataType.float16,
        num_hidden_layers=3,
        input_width=2,
        hidden_width=32,
        output_width=3,
        hidden_act=ReLUAct(),
        output_act=NoneAct(),
    )

    # For 2D or 3D inputs, we can do even better with an input encoding
    # We need to adjust the input width of the MLP to take the additional
    # outputs from the encoding
    encoding = FrequencyEncoding(spy.DataType.float16, 2, 3)
    mlp_with_encoding = ModuleChain(
        encoding,
        TrainableMLP(
            device,
            spy.DataType.float16,
            num_hidden_layers=3,
            input_width=encoding.fan_out,
            hidden_width=32,
            output_width=3,
            hidden_act=LeakyReLUAct(),
            output_act=SigmoidAct(),
        ),
    )

    # We're not limited to predefined modules - for example, try using the custom
    # activation from the slang file:
    activation = SigmoidAct()

    # Now take the working model and scale up the number of weights by adding another layer
    larger_mlp = ModuleChain(
        encoding,
        TrainableMLP(
            device,
            spy.DataType.float16,
            num_hidden_layers=4,
            input_width=encoding.fan_out,
            hidden_width=32,
            output_width=3,
            hidden_act=LeakyReLUAct(),
            output_act=activation,
        ),
    )

    # Make a list of models to be optimized so we can compare them
    models: list[tuple[str, CoopVecModule]] = [
        ("BasicMLP", basic_mlp),
        ("FrequencyEncoding", mlp_with_encoding),
        ("MoreWeights", larger_mlp),
    ]

    texture_loader = spy.TextureLoader(device)
    target_tex = texture_loader.load_texture(
        SAMPLE_DIR / "nvidia-logo.png", {"load_as_srgb": False}
    )

    module = spy.Module.load_from_file(device, "SlangpyTraining.slang")

    ##
    ## Set up training constants.
    ## When we train interactively, choose smaller batches
    ## for faster feedback.
    ##
    batch_shape = (256, 256)
    learning_rate = 0.005
    grad_scale = 128.0
    loss_scale = grad_scale / math.prod(batch_shape)

    sample_target = 1000000000
    num_batches_per_epoch = 5000
    num_epochs = sample_target // (num_batches_per_epoch * math.prod(batch_shape))

    # You can also play with different losses. For images, L2 is not a bad default
    loss_name = "rtxns::mlp::L2<float, 3>"

    # Instantiate the slang RNG from the loaded module,
    # seeded with a random buffer of uints
    pcg = np.random.PCG64(seed=12345)
    seeds = pcg.random_raw(batch_shape).astype(np.uint32)
    rng = module.RNG(seeds)

    # Fill a buffer with UVs for later evaluating the model during training
    vis_resolution = 256
    span = np.linspace(0, 1, vis_resolution, dtype=np.float32)
    vis_uvs_np = np.stack(np.broadcast_arrays(span[None, :], span[:, None]), axis=2)
    vis_uvs = spy.NDBuffer(
        device, module.float2.as_struct(), shape=(vis_resolution, vis_resolution)
    )
    vis_uvs.copy_from_numpy(vis_uvs_np)

    # GPU profiler — wraps each batch in a "train_step" debug group (visible in
    # Nsight Graphics) and, with timestamps enabled, records nanosecond GPU
    # timings that are drained at the end of every epoch. One pool is reused
    # across all models to keep allocation overhead negligible; sized to one
    # full epoch worth of batches.
    profiler = GpuProfiler(
        device,
        timestamps_enabled=True,
        max_regions=num_batches_per_epoch + 16,
    )

    for model_name, model in models:
        print(f"Training model {model_name}")

        assert len(model.parameters()) == 1, (
            "Only one set of parameters is supported in this sample"
        )
        assert model.fan_in == 2 and model.fan_out == 3, (
            "Model must have 2 inputs (UV) and 3 outputs (RGB)"
        )

        ##
        ## Set up optimizer and specialize the slang functions to our model
        ##
        grads = model.gradients()[0]
        parameters = model.parameters()[0]

        parametersF = module.ConvertToFloat(parameters)

        # These match up with the argument names of optimizerStep in SlangpyTraining.slang
        optimizer_state = {
            "moments1": spy.NDBuffer.zeros_like(parametersF),
            "moments2": spy.NDBuffer.zeros_like(parametersF),
            "paramF": parametersF,
            "paramH": parameters,
            "grad": grads,
            "learningRate": learning_rate,
            "gradScale": grad_scale,
        }
        num_params = parameters.shape[0]

        # Specialize slang functions by substituting generic parameters
        optimizer_step = module.OptimizerStep
        train_texture = module[f"TrainTexture<{model.type_name}, {loss_name} >"]
        eval_model = module[f"EvalModel<{model.type_name} >"]

        # Begin main training loop
        iteration = 1
        for epoch in range(num_epochs):
            start = time.time()

            cmd = device.create_command_encoder()
            # cmd.begin_compute_pass()
            # Each batch is submitted to a command buffer
            with profiler.region(cmd, f"epoch_{epoch + 1}", color=COLOR_TRAIN):
                for batch in range(num_batches_per_epoch):
                    with profiler.region(cmd, "train_step", color=COLOR_TRAIN):
                        # Compute gradients
                        train_texture.append_to(cmd, model, rng, target_tex, loss_scale)
                        # Do one parameter optimization step using those gradients
                        optimizer_step.append_to(
                            cmd,
                            idx=grid((num_params,)),
                            iteration=iteration,
                            **optimizer_state,
                        )
                    iteration += 1

            device.submit_command_buffer(cmd.finish())
            device.wait()
            end = time.time()

            # Drain the profiler — blocks on device.wait() internally, reads
            # back the resolved timestamp buffer, then resets slot allocation
            # for the next epoch.
            epoch_trees = profiler.collect()
            step_stats = aggregate_region_means([epoch_trees])

            # Print out progress info
            elapsed = end - start
            num_samples_per_epoch = math.prod(batch_shape) * num_batches_per_epoch
            progress = (num_samples_per_epoch * (epoch + 1)) // 1000000
            train_step_stats = step_stats.get(f"epoch_{epoch + 1}/train_step", {})
            train_step_mean_ms = train_step_stats.get("mean_ms", float("nan"))
            train_step_min_ms = train_step_stats.get("min_ms", float("nan"))
            train_step_max_ms = train_step_stats.get("max_ms", float("nan"))
            info = (
                f"Epoch {epoch + 1} complete, "
                f"{progress}/{sample_target // 1000000} MSamples: "
                f"Time: {elapsed:.3f}s "
                f"Throughput: {num_samples_per_epoch / elapsed * 1e-6:.2f} MSamples/s "
                f"GPU train_step: mean={train_step_mean_ms:.3f}ms "
                f"min={train_step_min_ms:.3f}ms max={train_step_max_ms:.3f}ms"
            )
            print(info)

        print("Training complete!")

        # Evaluate the trained model and write out an image
        prediction = eval_model(model, vis_uvs, _result=np.ndarray)
        Image.fromarray((prediction * 255).astype(np.uint8)).save(
            OUTPUT_DIR / f"SlangpyTraining-{model_name}.png"
        )

        # strore the trained model weights as JSON for later use
        model_dict = model.serialize()
        with open(OUTPUT_DIR / f"SlangpyTraining-{model_name}-weights.json", "w") as f:
            f.write(json.dumps(model_dict, indent=4))


if __name__ == "__main__":
    training_main()
