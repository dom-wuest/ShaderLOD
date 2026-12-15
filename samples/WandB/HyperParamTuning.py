# This software contains source code provided by NVIDIA Corporation.
# Adapted from the NVIDIA RTX Neural Shading (RTXNS) SDK samples, see
# ATTRIBUTION.md and LICENSES/NVIDIA_RTX_SDK_LICENSE.txt.
#
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
import wandb

import slangpy as spy
from slangpy.experimental.gridarg import grid

import numpy as np
import math
import time
from pathlib import Path

from rtxns.NeuralModules import (
    TrainableMLP,
)
from rtxns.NeuralModules import (
    LeakyReLUAct,
    SigmoidAct,
)

from common.DeviceUtils import create_spy_device


# 1: Define objective/training function
def objective(run: wandb.Run):
    SAMPLE_DIR = Path(__file__).parent
    OUTPUT_DIR = SAMPLE_DIR.parent.parent / "output"

    # create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(exist_ok=True)

    config = run.config

    # Create device, the function automatically detects which modules are
    # imported and adds their shader directories to the include path
    device = create_spy_device(
        include_paths=[SAMPLE_DIR],
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )

    model = TrainableMLP(
        device,
        spy.DataType.float16,
        num_hidden_layers=config.num_hidden_layers,
        input_width=2,
        hidden_width=config.hidden_width,
        output_width=3,
        hidden_act=LeakyReLUAct(),
        output_act=SigmoidAct(),
    )

    texture_loader = spy.TextureLoader(device)
    target_tex = texture_loader.load_texture(
        SAMPLE_DIR.parent / "SlangpyTraining" / "nvidia-logo.png", {"load_as_srgb": False}
    )

    module = spy.Module.load_from_file(device, "training.slang")

    ##
    ## Set up training constants.
    ## When we train interactively, choose smaller batches
    ## for faster feedback.
    ##
    batch_shape = (256, 256)
    learning_rate = config.lr
    grad_scale = 128.0
    loss_scale = grad_scale / math.prod(batch_shape)

    sample_target = config.num_samples_b * 1000000000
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

    print("Training the model")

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
    eval_loss = module[f"EvalLoss<{loss_name} >"]

    # Begin main training loop
    iteration = 1
    for epoch in range(num_epochs):
        start = time.time()

        cmd = device.create_command_encoder()
        # cmd.begin_compute_pass()
        # Each batch is submitted to a command buffer
        for batch in range(num_batches_per_epoch):
            # Compute gradients
            train_texture.append_to(cmd, model, rng, target_tex, loss_scale)
            # Do one parameter optimization step using those gradients
            optimizer_step.append_to(
                cmd, idx=grid((num_params,)), iteration=iteration, **optimizer_state
            )
            # optimizer_step.append_to(cmd, idx=spy.call_id((num_params, )), iteration=iteration, moments1=optimizer_state["moments1"])
            iteration += 1

        device.submit_command_buffer(cmd.finish())
        device.wait()
        end = time.time()

        # Print out progress info
        elapsed = end - start
        num_samples_per_epoch = math.prod(batch_shape) * num_batches_per_epoch
        progress = (num_samples_per_epoch * (epoch + 1)) // 1000000
        info = (
            f"Epoch {epoch + 1} complete, "
            f"{progress}/{sample_target // 1000000} MSamples: "
            f"Time: {elapsed:.3f}s "
            f"Throughput: {num_samples_per_epoch / elapsed * 1e-6:.2f} MSamples/s"
        )

        current_prediction = eval_model(model, vis_uvs, _result=np.ndarray)
        loss_val = np.mean(
            eval_loss(vis_uvs, current_prediction, target_tex, _result=np.ndarray)
        )
        info += f" Loss: {loss_val:.3f}"
        print(info)
        run.log({"train-loss": loss_val, "epoch": epoch + 1, "train-time": elapsed})

    print("Training complete!")
    return loss_val

    # Evaluate the trained model and write out an image
    # prediction = eval_model(model, vis_uvs, _result=np.ndarray)
    # Image.fromarray((prediction * 255).astype(np.uint8)).save(
    #    OUTPUT_DIR / f"SlangpyTraining-{model_name}.png"
    # )

    # strore the trained model weights as JSON for later use
    # model_dict = model.serialize()
    # with open(OUTPUT_DIR / f"SlangpyTraining-{model_name}-weights.json", "w") as f:
    #    f.write(json.dumps(model_dict, indent=4))


def main():
    with wandb.init(project="ma-lsfss", tags=["sample-hyp", "bayes"]) as run:
        score = objective(run)
        run.log({"score": score})


# 2: Define the search space
sweep_configuration = {
    "method": "bayes",
    "metric": {"goal": "minimize", "name": "score"},
    "parameters": {
        "num_hidden_layers": {"values": [1, 2, 3, 4, 5]},
        "hidden_width": {"values": [16, 32, 64]},
        "num_samples_b": {"max": 10, "min": 1},
        "lr": {"max": 0.1, "min": 0.001},
    },
}

# 3: Start the sweep
sweep_id = wandb.sweep(sweep=sweep_configuration, project="ma-lsfss")

wandb.agent(sweep_id, function=main, count=15)
