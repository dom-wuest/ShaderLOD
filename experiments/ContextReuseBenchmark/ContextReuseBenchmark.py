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

from rtxns.NeuralModules import TrainableMLP, LeakyReLUAct, SigmoidAct

from common.DeviceUtils import create_spy_device


# Cache that allows optional reuse across sweep runs in the same process.
SPY_CONTEXT_CACHE = {}


def get_slang_context(sample_dir):
    cache_key = str(sample_dir.resolve())
    setup_start = time.time()

    if cache_key in SPY_CONTEXT_CACHE:
        context = SPY_CONTEXT_CACHE[cache_key]
        setup_elapsed = time.time() - setup_start
        return context, True, setup_elapsed

    # Create device once (or per run), and load long-lived module resources.
    device = create_spy_device(
        include_paths=[
            sample_dir
        ],  # Ensure the sample directory is in the include path for loading modules
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )
    module = spy.Module.load_from_file(device, "context_reuse_training.slang")
    texture_loader = spy.TextureLoader(device)
    target_tex = texture_loader.load_texture(
        sample_dir.parents[1] / "samples" / "SlangpyTraining" / "nvidia-logo.png", {"load_as_srgb": False}
    )

    context = {
        "device": device,
        "module": module,
        "target_tex": target_tex,
    }

    SPY_CONTEXT_CACHE[cache_key] = context

    setup_elapsed = time.time() - setup_start
    return context, False, setup_elapsed


def clear_slang_context_cache():
    SPY_CONTEXT_CACHE.clear()


# 1: Define objective/training function
def objective(config, run):
    SAMPLE_DIR = Path(__file__).parent
    full_run_start = time.time()

    context, _, context_setup_s = get_slang_context(SAMPLE_DIR)
    device = context["device"]
    module = context["module"]
    target_tex = context["target_tex"]

    run.log(
        {
            "setup/context_setup_s": context_setup_s,
        }
    )

    run.define_metric("train/epoch")
    run.define_metric("train/*", step_metric="train/epoch")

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

    start_time = time.time()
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
    end_time = time.time()
    specialization_time = end_time - start_time
    print(f"Specialized Slang functions in {specialization_time:.3f} seconds")
    run.log({"setup/specialization_time_s": specialization_time})

    # Begin main training loop
    run_start = time.time()
    iteration = 1
    last_loss_val = float("inf")
    total_samples = 0
    for epoch in range(num_epochs):
        epoch_start = time.time()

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
        epoch_end = time.time()

        # Print out progress info
        elapsed = epoch_end - epoch_start
        num_samples_per_epoch = math.prod(batch_shape) * num_batches_per_epoch
        total_samples += num_samples_per_epoch
        throughput_msamples_s = num_samples_per_epoch / elapsed * 1e-6
        progress = (num_samples_per_epoch * (epoch + 1)) // 1000000
        info = (
            f"Epoch {epoch + 1} complete, "
            f"{progress}/{sample_target // 1000000} MSamples: "
            f"Time: {elapsed:.3f}s "
            f"Throughput: {throughput_msamples_s:.2f} MSamples/s"
        )

        current_prediction = eval_model(model, vis_uvs, _result=np.ndarray)
        loss_val = np.mean(
            eval_loss(vis_uvs, current_prediction, target_tex, _result=np.ndarray)
        )
        last_loss_val = float(loss_val)
        info += f" Loss: {loss_val:.3f}"
        print(info)
        run.log(
            {
                "train/epoch": epoch + 1,
                "train/loss": float(loss_val),
                "train/epoch_duration_s": elapsed,
                "train/throughput_msamples_s": throughput_msamples_s,
                "train/samples_per_epoch": num_samples_per_epoch,
                "train/iteration": iteration,
            }
        )

    print("Training complete!")
    run_duration_s = time.time() - run_start
    avg_throughput_msamples_s = (
        (total_samples / run_duration_s) * 1e-6 if run_duration_s > 0 else 0.0
    )

    run.summary["score"] = last_loss_val
    run.summary["train/final_loss"] = last_loss_val
    run.summary["train/run_duration_s"] = run_duration_s
    run.summary["train/avg_throughput_msamples_s"] = avg_throughput_msamples_s
    run.summary["train/total_samples"] = int(total_samples)
    run.summary["setup/context_setup_s"] = context_setup_s
    run.summary["run/total_duration_s"] = time.time() - full_run_start

    return last_loss_val


def run_single_case(project, group, case_name, config_dict):
    with wandb.init(
        project=project,
        group=group,
        job_type=case_name,
        tags=["context-reuse-benchmark", case_name],
        config=config_dict,
        name=f"{case_name}-{config_dict['num_hidden_layers']}x{config_dict['hidden_width']}",
    ) as run:
        score = objective(run.config, run)
        run.log({"score": score})
        return {
            "case": case_name,
            "run_id": run.id,
            "score": score,
            "duration_s": run.summary.get("train/run_duration_s", None),
            "total_duration_s": run.summary.get("run/total_duration_s", None),
            "avg_throughput_msamples_s": run.summary.get(
                "train/avg_throughput_msamples_s", None
            ),
            "context_setup_s": run.summary.get("setup/context_setup_s", None),
        }


def main():
    project = "ma-lsfss"
    benchmark_id = f"context-reuse-compare-{int(time.time())}"
    num_repetitions = 5

    # Use one fixed target config for fair comparison.
    target_config = {
        "num_hidden_layers": 3,
        "hidden_width": 64,
    }

    # Different config used only to create previous-run context for case 1.
    warmup_config = {
        "num_hidden_layers": 2,
        "hidden_width": 32,
    }

    all_results = []

    for repetition_idx in range(1, num_repetitions + 1):
        trial_label = f"{benchmark_id}-rep-{repetition_idx}"
        print(
            f"\nStarting repetition {repetition_idx}/{num_repetitions} "
            f"(trial={trial_label})"
        )

        # Ensure a known cache state and prime it with a different model config.
        clear_slang_context_cache()
        warmup_result = run_single_case(
            project,
            benchmark_id,
            "warmup-different-config",
            {**warmup_config, "repetition_idx": repetition_idx},
        )
        all_results.append(warmup_result)

        # 1) Target config reusing context from previous run (different config).
        reuse_from_different_result = run_single_case(
            project,
            benchmark_id,
            "target-reuse-from-different",
            {**target_config, "repetition_idx": repetition_idx},
        )
        all_results.append(reuse_from_different_result)

        # 2) Target config with a fresh context (cache cleared first).
        clear_slang_context_cache()
        fresh_context_result = run_single_case(
            project,
            benchmark_id,
            "target-fresh-context",
            {**target_config, "repetition_idx": repetition_idx},
        )
        all_results.append(fresh_context_result)

        # 3) Target config reusing context from previous run (same config).
        reuse_from_same_result = run_single_case(
            project,
            benchmark_id,
            "target-reuse-from-same",
            {**target_config, "repetition_idx": repetition_idx},
        )
        all_results.append(reuse_from_same_result)

    print(f"\nContext-reuse benchmark summary ({num_repetitions} repetitions)")
    for item in all_results:
        print(
            f"{item['case']}: run={item['run_id']} "
            f"score={item['score']:.6f} "
            f"duration_s={item['duration_s']} "
            f"total_duration_s={item['total_duration_s']} "
            f"avg_throughput_msamples_s={item['avg_throughput_msamples_s']} "
            f"context_setup_s={item['context_setup_s']}"
        )

    comparison_cases = [
        "target-reuse-from-different",
        "target-fresh-context",
        "target-reuse-from-same",
    ]
    print("\nPer-case averages (target runs only)")
    for case in comparison_cases:
        case_results = [r for r in all_results if r["case"] == case]
        if len(case_results) == 0:
            continue
        avg_score = float(np.mean([r["score"] for r in case_results]))
        avg_duration_s = float(np.mean([r["duration_s"] for r in case_results]))
        avg_total_duration_s = float(
            np.mean([r["total_duration_s"] for r in case_results])
        )
        avg_throughput = float(
            np.mean([r["avg_throughput_msamples_s"] for r in case_results])
        )
        avg_setup_s = float(np.mean([r["context_setup_s"] for r in case_results]))
        print(
            f"{case}: avg_score={avg_score:.6f}, "
            f"avg_duration_s={avg_duration_s:.3f}, "
            f"avg_total_duration_s={avg_total_duration_s:.3f}, "
            f"avg_throughput_msamples_s={avg_throughput:.3f}, "
            f"avg_context_setup_s={avg_setup_s:.6f}"
        )


if __name__ == "__main__":
    main()
