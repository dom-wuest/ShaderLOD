from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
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
from training_buffer.TrainingSampleBuffer import TrainingSampleBuffer
from training_loop.batch_provider import InMemoryDatasetBatchProvider
from training_loop.dataset import DatasetCollectionConfig, collect_dataset
from training_loop.evaluation import evaluate_renderer_pair
from training_loop.metrics import MSETextureMetricGPU
from training_loop.sampling import TimeUniformSampler
from training_loop.training import (
    ConstantLearningRateScheduler,
    NoEarlyStopping,
    TrainingLoopConfig,
    train_model,
)

_DEFAULT_BATCH_SIZES = [4096, 8192, 16384, 32768, 65536]
_SWEEP_METHOD = "bayes"
_MODEL_INPUT_WIDTH = 2
_MODEL_ENCODING_NUM_FREQUENCIES = 3
_MODEL_HIDDEN_LAYERS = 4
_MODEL_HIDDEN_WIDTH = 32
_MODEL_OUTPUT_WIDTH = 3
_LEARNING_RATE = 0.005


def _dataset_cache_key(
    *,
    shader_id: str,
    collect_shader_path: Path,
    width: int,
    height: int,
    train_time_interval: tuple[float, float],
    train_samples: int,
    validation_samples: int,
    random_seed: int,
) -> str:
    stat = collect_shader_path.stat()
    payload = {
        "shader_id": shader_id,
        "collect_shader_path": str(collect_shader_path.resolve()),
        "collect_shader_mtime_ns": int(stat.st_mtime_ns),
        "collect_shader_size": int(stat.st_size),
        "width": int(width),
        "height": int(height),
        "train_time_interval": [
            float(train_time_interval[0]),
            float(train_time_interval[1]),
        ],
        "train_samples": int(train_samples),
        "validation_samples": int(validation_samples),
        "random_seed": int(random_seed),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def _save_dataset_cache(
    *,
    cache_npz_path: Path,
    cache_meta_path: Path,
    train_samples_np: np.ndarray,
    validation_samples_np: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz_path,
        training_samples=train_samples_np,
        validation_samples=validation_samples_np,
    )
    cache_meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_dataset_cache(
    *,
    cache_npz_path: Path,
    cache_meta_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(cache_npz_path) as loaded:
        train_samples_np = np.asarray(loaded["training_samples"])
        validation_samples_np = np.asarray(loaded["validation_samples"])

    metadata: dict[str, Any] = {}
    if cache_meta_path.exists():
        metadata = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    return train_samples_np, validation_samples_np, metadata


def _upload_training_sample_buffer(
    *,
    device: spy.Device,
    sample_rows: np.ndarray,
) -> TrainingSampleBuffer:
    if sample_rows.ndim != 2:
        raise ValueError(
            f"Expected cached sample array with 2 dims, got shape {sample_rows.shape}"
        )
    buffer = TrainingSampleBuffer(
        device=device,
        dtype=spy.DataType.float32,
        elem_size=int(sample_rows.shape[1]),
        num_elems=int(sample_rows.shape[0]),
    )
    buffer.copy_from_numpy(sample_rows)
    return buffer


def _build_model(device: spy.Device) -> ModuleChain:
    encoding = FrequencyEncoding(
        spy.DataType.float16,
        _MODEL_INPUT_WIDTH,
        _MODEL_ENCODING_NUM_FREQUENCIES,
    )
    mlp = TrainableMLP(
        device=device,
        dtype=spy.DataType.float16,
        num_hidden_layers=_MODEL_HIDDEN_LAYERS,
        input_width=encoding.fan_out,
        hidden_width=_MODEL_HIDDEN_WIDTH,
        output_width=_MODEL_OUTPUT_WIDTH,
        hidden_act=LeakyReLUAct(),
        output_act=SigmoidAct(),
    )
    return ModuleChain(encoding, mlp)


def _derive_run_seed(*, run_id: str, base_seed: int) -> int:
    digest = hashlib.sha1(run_id.encode("utf-8")).hexdigest()
    run_component = int(digest[:8], 16)
    # Keep seed in positive int32 range for numpy Generator.
    return int((int(base_seed) + run_component) % (2**31 - 1))


def _resolve_dataset_cache_paths(
    *,
    args: argparse.Namespace,
    shader_id: str,
    collect_shader_path: Path,
    train_samples: int,
    validation_samples: int,
    dataset_random_seed: int,
) -> tuple[str, Path, Path]:
    dataset_cache_dir = args.output_dir / shader_id / "dataset_cache"
    cache_key = _dataset_cache_key(
        shader_id=shader_id,
        collect_shader_path=collect_shader_path,
        width=int(args.width),
        height=int(args.height),
        train_time_interval=(
            float(args.train_time_interval[0]),
            float(args.train_time_interval[1]),
        ),
        train_samples=train_samples,
        validation_samples=validation_samples,
        random_seed=dataset_random_seed,
    )
    cache_npz_path = dataset_cache_dir / f"dataset-{cache_key}.npz"
    cache_meta_path = dataset_cache_dir / f"dataset-{cache_key}.json"
    return cache_key, cache_npz_path, cache_meta_path


def _validate_wandb_import() -> None:
    required_attrs = ("init", "sweep", "agent", "Artifact")
    missing = [name for name in required_attrs if not hasattr(wandb, name)]
    if missing:
        raise RuntimeError(
            "Imported module 'wandb' does not expose required W&B APIs "
            f"(missing: {missing}). This often means Python imported the local "
            "'./wandb' directory instead of the package. Run with 'uv run python ...'."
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a W&B Bayesian sweep over batch size for train_slangtoy-style "
            "training + evaluation in one run per trial."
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
        "--train-buffer-samples",
        type=int,
        default=256 * 256,  # full image
        help=(
            "Number of samples stored in the pre-collected training dataset buffer. "
            "Must be divisible by all batch sizes for exact sample accounting."
        ),
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help=(
            "Number of full-dataset epochs. "
            "Total target samples seen = num_epochs * train_buffer_samples."
        ),
    )
    parser.add_argument(
        "--validation-samples",
        type=int,
        default=4096,
        help="Number of samples in the fixed validation dataset buffer.",
    )
    parser.add_argument(
        "--eval-frames", type=int, default=100, help="Number of evaluation frames"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "sweep_batch_size_slangtoy",
        help="Directory for model and rendered outputs",
    )

    parser.add_argument(
        "--project", type=str, default="ma-lsfss", help="W&B project name"
    )
    parser.add_argument("--entity", type=str, default=None, help="W&B entity")
    parser.add_argument(
        "--sweep-id",
        type=str,
        default=None,
        help="Existing W&B sweep ID; creates one if omitted",
    )
    parser.add_argument(
        "--sweep-count", type=int, default=20, help="Number of agent trials to run"
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=_DEFAULT_BATCH_SIZES,
        help="Discrete batch sizes for the sweep search space",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline"],
        default="online",
        help="W&B mode for sweep trials (Bayes requires online)",
    )

    parser.add_argument(
        "--mse-ref",
        type=float,
        default=1e-3,
        help="Reference MSE for normalized composite score",
    )
    parser.add_argument(
        "--gpu-ms-ref",
        type=float,
        default=5e-2,
        help="Reference inference GPU time (ms) for normalized composite score",
    )
    parser.add_argument(
        "--objective-w-mse",
        type=float,
        default=0.7,
        help="Weight of normalized MSE in composite score",
    )
    parser.add_argument(
        "--objective-w-gpu",
        type=float,
        default=0.3,
        help="Weight of normalized inference GPU time in composite score",
    )

    parser.add_argument(
        "--max-collection-renders",
        type=int,
        default=2_000,
        help="Maximum number of render calls allowed during one-time dataset collection",
    )
    parser.add_argument(
        "--dataset-random-seed",
        type=int,
        default=7,
        help="Random seed used once for dataset collection + train/validation split.",
    )
    parser.add_argument(
        "--training-seed-base",
        type=int,
        default=7,
        help="Base value used to derive a different training seed for each sweep run.",
    )
    parser.add_argument(
        "--prepare-dataset-only",
        action="store_true",
        help="Collect/cache the dataset in a dedicated run and exit without starting sweep.",
    )

    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not args.batch_sizes:
        raise ValueError("--batch-sizes must include at least one value")
    if any(batch_size <= 0 for batch_size in args.batch_sizes):
        raise ValueError("all --batch-sizes values must be > 0")
    if args.sweep_count <= 0:
        raise ValueError("--sweep-count must be > 0")
    if args.train_buffer_samples <= 0:
        raise ValueError("--train-buffer-samples must be > 0")
    if args.num_epochs <= 0:
        raise ValueError("--num-epochs must be > 0")
    if args.validation_samples <= 0:
        raise ValueError("--validation-samples must be > 0")
    if args.max_collection_renders <= 0:
        raise ValueError("--max-collection-renders must be > 0")
    if args.dataset_random_seed < 0:
        raise ValueError("--dataset-random-seed must be >= 0")
    if args.training_seed_base < 0:
        raise ValueError("--training-seed-base must be >= 0")
    for batch_size in args.batch_sizes:
        if args.train_buffer_samples % batch_size != 0:
            raise ValueError(
                "--train-buffer-samples must be divisible by each batch size for "
                "exact per-epoch sample accounting. "
                f"Got train_buffer_samples={args.train_buffer_samples}, "
                f"batch_size={batch_size}."
            )
    if args.mse_ref <= 0.0:
        raise ValueError("--mse-ref must be > 0")
    if args.gpu_ms_ref <= 0.0:
        raise ValueError("--gpu-ms-ref must be > 0")
    if args.objective_w_mse < 0.0 or args.objective_w_gpu < 0.0:
        raise ValueError("objective weights must be >= 0")
    if args.objective_w_mse + args.objective_w_gpu <= 0.0:
        raise ValueError("sum of objective weights must be > 0")
    if args.wandb_mode == "offline":
        raise ValueError(
            "Bayesian sweeps require online mode with W&B sweep controller; "
            "offline mode is not supported for this Bayes sweep setup."
        )


def _build_sweep_configuration(batch_sizes: Sequence[int]) -> dict[str, object]:
    unique_batch_sizes = sorted(set(int(value) for value in batch_sizes))
    return {
        "method": _SWEEP_METHOD,
        "metric": {"goal": "minimize", "name": "objective/composite_score"},
        "parameters": {
            "batch_size": {"values": unique_batch_sizes},
        },
    }


def _create_or_use_sweep(args: argparse.Namespace) -> str:
    if args.sweep_id:
        print(f"Using existing sweep id: {args.sweep_id}")
        return args.sweep_id

    sweep_configuration = _build_sweep_configuration(args.batch_sizes)
    sweep_id = wandb.sweep(
        sweep=sweep_configuration,
        project=args.project,
        entity=args.entity,
    )
    print(f"Created sweep id: {sweep_id}")
    return sweep_id


def _collect_dataset_once(args: argparse.Namespace) -> tuple[Path, Path]:
    config_path = _require_file(args.config, "shader config")
    config = load_shader_config(config_path)
    shader_dir = config_path.parent
    collect_shader_path = _require_file(
        shader_dir / "renderpass_0_collect.slang",
        "training collection shader (renderpass_0_collect.slang)",
    )

    train_samples = int(args.train_buffer_samples)
    validation_samples = int(args.validation_samples)
    dataset_seed = int(args.dataset_random_seed)
    sample_width = _MODEL_INPUT_WIDTH + _MODEL_OUTPUT_WIDTH

    cache_key, cache_npz_path, cache_meta_path = _resolve_dataset_cache_paths(
        args=args,
        shader_id=config.shader_id,
        collect_shader_path=collect_shader_path,
        train_samples=train_samples,
        validation_samples=validation_samples,
        dataset_random_seed=dataset_seed,
    )
    if cache_npz_path.exists() and cache_meta_path.exists():
        print(f"Dataset cache already exists: {cache_npz_path}")
        return cache_npz_path, cache_meta_path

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
    dataset_config = DatasetCollectionConfig(
        sample_shape=(sample_width,),
        train_samples=train_samples,
        validation_samples=validation_samples,
        buffer_name_prefix="tb",
        random_seed=dataset_seed,
        max_collection_renders=int(args.max_collection_renders),
        log_dataset_artifact=True,
        dataset_artifact_name=f"{config.shader_id}-dataset",
    )

    run_name = f"dataset-collection-{config.shader_id}-{cache_key}"
    with wandb.init(
        project=args.project,
        entity=args.entity,
        mode=args.wandb_mode,
        name=run_name,
        job_type="dataset_collection",
        tags=["sample", "training-loop", "batch-size-sweep", "dataset-collection"],
    ) as dataset_run:
        collected_dataset = collect_dataset(
            device=device,
            run=dataset_run,
            renderer=collect_renderer,
            uniform_sampling_strategy=train_sampler,
            config=dataset_config,
        )

        train_samples_np = collected_dataset.train_buffer.get_data().copy()
        validation_samples_np = collected_dataset.validation_buffer.get_data().copy()
        metadata: dict[str, Any] = {
            "dataset/cache_key": cache_key,
            "dataset/cache_npz_path": str(cache_npz_path.resolve()),
            "dataset/cache_meta_path": str(cache_meta_path.resolve()),
            "dataset/config/shader_id": config.shader_id,
            "dataset/config/train_buffer_samples": train_samples,
            "dataset/config/validation_samples": validation_samples,
            "dataset/config/width": int(args.width),
            "dataset/config/height": int(args.height),
            "dataset/config/train_time_interval": [
                float(args.train_time_interval[0]),
                float(args.train_time_interval[1]),
            ],
            "dataset/config/random_seed": dataset_seed,
            "dataset/collection/frames_rendered": int(
                collected_dataset.frames_rendered
            ),
            "dataset/collection/total_duration_s": float(
                collected_dataset.collection_duration_s
            ),
            "dataset/collection/samples_per_frame": collected_dataset.samples_per_frame,
            "dataset/collection/uniforms_used": collected_dataset.uniforms_used,
        }
        _save_dataset_cache(
            cache_npz_path=cache_npz_path,
            cache_meta_path=cache_meta_path,
            train_samples_np=train_samples_np,
            validation_samples_np=validation_samples_np,
            metadata=metadata,
        )

        dataset_run.summary["dataset/collection/run_name"] = run_name
        for key, value in metadata.items():
            dataset_run.summary[key] = value

    print(f"Collected dataset once and cached to: {cache_npz_path}")
    return cache_npz_path, cache_meta_path


def _run_trial(run: wandb.Run, args: argparse.Namespace) -> None:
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

    batch_size = int(run.config.get("batch_size", args.batch_sizes[0]))
    train_samples_in_buffer = int(args.train_buffer_samples)
    num_epochs = int(args.num_epochs)
    validation_samples = int(args.validation_samples)
    iterations_per_epoch = train_samples_in_buffer // batch_size
    target_iterations = int(num_epochs * iterations_per_epoch)
    target_total_train_samples_seen = int(num_epochs * train_samples_in_buffer)

    output_dir = args.output_dir / config.shader_id / f"batch_{batch_size}" / run.id
    output_dir.mkdir(parents=True, exist_ok=True)

    device = create_spy_device(
        include_paths=[shader_dir, Path(__file__).parent],
        enable_debug_layers=False,
        enable_compilation_reports=False,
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

    model = _build_model(device)
    run_seed = _derive_run_seed(run_id=run.id, base_seed=int(args.training_seed_base))

    training_config = TrainingLoopConfig(
        batch_size=batch_size,
        max_iterations=target_iterations,
        grad_scale=128.0,
        random_seed=run_seed,
    )
    dataset_seed = int(args.dataset_random_seed)
    learning_rate_scheduler = ConstantLearningRateScheduler(
        learning_rate=_LEARNING_RATE
    )
    no_early_stopping = NoEarlyStopping()

    loss_name = f"rtxns::mlp::L2<float, {model.fan_out}>"

    cache_key, cache_npz_path, cache_meta_path = _resolve_dataset_cache_paths(
        args=args,
        shader_id=config.shader_id,
        collect_shader_path=collect_shader_path,
        train_samples=train_samples_in_buffer,
        validation_samples=validation_samples,
        dataset_random_seed=dataset_seed,
    )
    if not cache_npz_path.exists():
        raise RuntimeError(
            "Dataset cache does not exist for this sweep configuration. "
            "Run dataset preparation first or re-run this script without deleting cache. "
            f"Expected cache: {cache_npz_path}"
        )

    cached_train_samples, cached_validation_samples, _ = _load_dataset_cache(
        cache_npz_path=cache_npz_path,
        cache_meta_path=cache_meta_path,
    )
    if cached_train_samples.shape[0] != train_samples_in_buffer:
        raise RuntimeError(
            "Cached training sample count does not match requested configuration: "
            f"{cached_train_samples.shape[0]} != {train_samples_in_buffer}"
        )
    if cached_validation_samples.shape[0] != validation_samples:
        raise RuntimeError(
            "Cached validation sample count does not match requested configuration: "
            f"{cached_validation_samples.shape[0]} != {validation_samples}"
        )
    if cached_train_samples.shape[1] != model.fan_in + model.fan_out:
        raise RuntimeError(
            "Cached training sample width does not match current model IO shape: "
            f"{cached_train_samples.shape[1]} != {model.fan_in + model.fan_out}"
        )
    if cached_validation_samples.shape[1] != model.fan_in + model.fan_out:
        raise RuntimeError(
            "Cached validation sample width does not match current model IO shape: "
            f"{cached_validation_samples.shape[1]} != {model.fan_in + model.fan_out}"
        )

    train_buffer = _upload_training_sample_buffer(
        device=device,
        sample_rows=cached_train_samples,
    )
    validation_buffer = _upload_training_sample_buffer(
        device=device,
        sample_rows=cached_validation_samples,
    )

    batch_provider = InMemoryDatasetBatchProvider(
        device=device,
        training_buffer=train_buffer,
        validation_buffer=validation_buffer,
    )

    train_result = train_model(
        model=model,
        device=device,
        run=run,
        batch_provider=batch_provider,
        learning_rate_scheduler=learning_rate_scheduler,
        early_stopping_criteria=no_early_stopping,
        loss_name=loss_name,
        config=training_config,
    )

    run.summary["train/config/shader_id"] = config.shader_id
    run.summary["train/config/shader_name"] = config.shader_name
    run.summary["train/config/reference_shader_path"] = str(
        reference_shader_path.resolve()
    )
    run.summary["train/config/collect_shader_path"] = str(collect_shader_path.resolve())
    run.summary["train/config/model_input_dim"] = model.fan_in
    run.summary["train/config/model_output_dim"] = model.fan_out
    run.summary["train/config/model_hidden_layers"] = _MODEL_HIDDEN_LAYERS
    run.summary["train/config/model_hidden_width"] = _MODEL_HIDDEN_WIDTH
    run.summary["train/config/encoding_input_width"] = _MODEL_INPUT_WIDTH
    run.summary["train/config/encoding_num_frequencies"] = (
        _MODEL_ENCODING_NUM_FREQUENCIES
    )
    run.summary["train/config/learning_rate"] = _LEARNING_RATE
    run.summary["train/config/train_buffer_samples"] = train_samples_in_buffer
    run.summary["train/config/validation_samples"] = validation_samples
    run.summary["train/config/num_epochs"] = num_epochs
    run.summary["train/config/random_seed"] = run_seed
    run.summary["dataset/cache_key"] = cache_key
    run.summary["dataset/cache_npz_path"] = str(cache_npz_path.resolve())
    run.summary["train/config/total_train_samples_target"] = (
        target_total_train_samples_seen
    )
    run.summary["train/config/target_iterations"] = target_iterations
    run.summary["train/config/early_stopping"] = "disabled"
    run.summary["train/target_total_samples"] = target_total_train_samples_seen
    run.summary["train/target_iterations"] = target_iterations
    run.summary["train/actual_total_samples"] = (
        train_result.iterations_completed * batch_size
    )

    model_dict = model.serialize()
    model_json_path = output_dir / f"{config.shader_id}-weights.json"
    with model_json_path.open("w", encoding="utf-8") as file:
        json.dump(model_dict, file, indent=4)

    inference_model = InferenceModule(device, model_dict)
    initializer_header = shader_dir / "model_initializer_autogen.h"
    _write_inference_header(
        output_path=initializer_header, inference_model=inference_model
    )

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

    _log_render_artifact(
        run=run,
        artifact_base_name=f"{config.shader_id}-final-renders",
        image_paths=[reference_image_path, inference_image_path],
    )
    run.summary["eval/reference_image_path"] = str(reference_image_path.resolve())
    run.summary["eval/inference_image_path"] = str(inference_image_path.resolve())
    run.summary["eval/reference_shader_path"] = str(reference_shader_path.resolve())
    run.summary["eval/inference_shader_path"] = str(infer_shader_path.resolve())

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

    eval_result = evaluate_renderer_pair(
        reference_renderer=reference_renderer,
        inference_renderer=inference_renderer,
        metric=eval_metric,
        uniform_sampling_strategy=eval_sampler,
        num_frames=args.eval_frames,
        run=run,
        device=device,
    )

    inference_gpu_time_ms = eval_result.inference_gpu_time_ms_mean
    if inference_gpu_time_ms is None:
        selected_gpu_time_ms = eval_result.inference_render_time_ms_mean
        gpu_time_source = "selected_render_time"
    else:
        selected_gpu_time_ms = inference_gpu_time_ms
        gpu_time_source = "gpu"

    mse_norm = eval_result.error_mean / float(args.mse_ref)
    gpu_time_norm = selected_gpu_time_ms / float(args.gpu_ms_ref)
    composite_score = (
        float(args.objective_w_mse) * mse_norm
        + float(args.objective_w_gpu) * gpu_time_norm
    )

    run.log(
        {
            "objective/composite_score": composite_score,
            "objective/mse_norm": mse_norm,
            "objective/gpu_time_norm": gpu_time_norm,
        }
    )

    run.summary["sweep/batch_size"] = batch_size
    run.summary["sweep/method"] = _SWEEP_METHOD
    run.summary["objective/composite_score"] = composite_score
    run.summary["objective/mse_norm"] = mse_norm
    run.summary["objective/gpu_time_norm"] = gpu_time_norm
    run.summary["objective/gpu_time_source"] = gpu_time_source

    print(f"Run {run.id} finished")
    print(f"Batch size: {batch_size}")
    print(f"Training seed: {run_seed}")
    print(f"Epochs: {num_epochs}")
    print(f"Samples in training buffer: {train_samples_in_buffer}")
    print(f"Target iterations: {target_iterations}")
    print(f"Target samples seen: {target_total_train_samples_seen}")
    print(f"Actual samples: {train_result.iterations_completed * batch_size}")
    print(f"Training finish reason: {train_result.finish_reason}")
    print(f"Final training loss: {train_result.final_train_loss:.8f}")
    print(f"Final validation loss: {train_result.final_validation_loss:.8f}")
    print(f"Mean evaluation MSE: {eval_result.error_mean:.8f}")
    print(f"Inference time source: {gpu_time_source}")
    print(f"Composite score: {composite_score:.8f}")


def _run_agent_once(args: argparse.Namespace) -> None:
    with wandb.init(
        project=args.project,
        entity=args.entity,
        mode=args.wandb_mode,
        tags=["sample", "training-loop", "train-slangtoy", "batch-size-sweep"],
    ) as run:
        _run_trial(run, args)


def main() -> None:
    _validate_wandb_import()
    args = _parse_args()
    _validate_args(args)

    _collect_dataset_once(args)
    if args.prepare_dataset_only:
        print("Dataset preparation completed. Skipping sweep (--prepare-dataset-only).")
        return

    sweep_id = _create_or_use_sweep(args)
    wandb.agent(
        sweep_id,
        function=lambda: _run_agent_once(args),
        count=args.sweep_count,
        project=args.project,
        entity=args.entity,
    )


if __name__ == "__main__":
    main()
