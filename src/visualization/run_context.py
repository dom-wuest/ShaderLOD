"""Load and validate replay artifacts for a persisted surrogate run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline.config import TrajectoryConfig
from pipeline.shader_check import validate_shader_assets
from pipeline.trajectory import build_trajectory
from shader_cfg.ShaderConfig import ShaderConfig


@dataclass(frozen=True)
class RunRenderContext:
    run_dir: Path
    run_id: str
    shader_id: str
    target_function: str
    backend: str
    trial_id: str
    trial_dir: Path
    render_width: int
    render_height: int
    trajectory_uniforms: list[dict[str, Any]]
    shader_config: ShaderConfig
    shader_dir: Path
    canonical_shader_path: Path
    inference_shader_path: Path

    @property
    def default_output_path(self) -> Path:
        return self.run_dir / "generated" / "video.mp4"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_trial_id(summary: dict[str, Any], requested_trial_id: str | None) -> str:
    if requested_trial_id:
        return requested_trial_id

    sweep = summary.get("sweep")
    if not isinstance(sweep, dict):
        raise ValueError("summary.json does not contain a sweep section")

    best_trial_id = sweep.get("best_trial_id")
    if isinstance(best_trial_id, str) and best_trial_id:
        return best_trial_id

    # Multi-objective runs leave best_trial_id unset — there is no single best,
    # so fall back to a representative point from the Pareto frontier.
    pareto_ids = sweep.get("pareto_trial_ids")
    if isinstance(pareto_ids, list) and pareto_ids:
        first = pareto_ids[0]
        if isinstance(first, str) and first:
            return first

    raise ValueError(
        "No trial id was provided and summary.json has neither "
        "sweep.best_trial_id nor a sweep.pareto_trial_ids entry"
    )


def _resolve_default_render_size(resolved_config: dict[str, Any]) -> tuple[int, int]:
    evaluation = resolved_config.get("evaluation")
    if isinstance(evaluation, dict):
        cr = evaluation.get("correctness_resolution")
        if isinstance(cr, (list, tuple)) and len(cr) == 2:
            return int(cr[0]), int(cr[1])

    render_cfg = resolved_config.get("render")
    if isinstance(render_cfg, dict):
        return int(render_cfg.get("width", 256)), int(render_cfg.get("height", 256))

    return 256, 256


def resolve_run_render_size(
    run_dir: Path | str,
    *,
    render_width: int | None = None,
    render_height: int | None = None,
) -> tuple[int, int]:
    """The run's default render size, independent of any trial.

    Same resolution :func:`load_run_render_context` would pick, but without
    requiring a trial (whose inference shader may be missing, or which may not
    exist at all) — for callers that only need the size, or that render the
    canonical shader alone.
    """
    resolved_config = _read_json(Path(run_dir) / "resolved_config.json")
    default_width, default_height = _resolve_default_render_size(resolved_config)
    return (
        int(render_width) if render_width is not None else default_width,
        int(render_height) if render_height is not None else default_height,
    )


def _normalize_uniforms(
    uniforms: list[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    resolution = (float(width), float(height), 1.0)
    for sample in uniforms:
        sample_dict = dict(sample)
        sample_dict["iResolution"] = resolution
        normalized.append(sample_dict)
    return normalized


def _load_trajectory_from_resolved_config(
    *,
    resolved_config: dict[str, Any],
    run_dir: Path,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    evaluation = resolved_config.get("evaluation")
    if isinstance(evaluation, dict):
        samples = evaluation.get("trajectory_samples")
        if isinstance(samples, list) and samples:
            return _normalize_uniforms(
                [dict(sample) for sample in samples], width, height
            )

    trajectory_path = run_dir / "trajectory.json"
    if trajectory_path.is_file():
        payload = _read_json(trajectory_path)
        uniforms = payload.get("uniforms")
        if isinstance(uniforms, list) and uniforms:
            return _normalize_uniforms(
                [dict(sample) for sample in uniforms], width, height
            )

    trajectory_cfg_raw = {}
    if isinstance(evaluation, dict) and isinstance(evaluation.get("trajectory"), dict):
        trajectory_cfg_raw = dict(evaluation["trajectory"])

    cfg = TrajectoryConfig(
        type=str(trajectory_cfg_raw.get("type", "linear_time")),
        num_samples=int(trajectory_cfg_raw.get("num_samples", 100)),
        time_interval=tuple(trajectory_cfg_raw.get("time_interval", [0.0, 10.0])),
        iFrame=int(trajectory_cfg_raw.get("iFrame", 32)),
        iMouse=tuple(trajectory_cfg_raw.get("iMouse", [0.0, 0.0, 0.0, 0.0])),
    )
    trajectory = build_trajectory(
        cfg,
        resolution=(float(width), float(height), 1.0),
    )
    return trajectory.uniforms


def _read_lut_sampling(trial_dir: Path) -> str:
    """Read the LUT sampling mode ('linear' | 'nn') from the trial's hparams."""
    hparams_path = trial_dir / "hparams.json"
    if hparams_path.is_file():
        hparams = json.loads(hparams_path.read_text(encoding="utf-8"))
        sampling = str(hparams.get("sampling", "linear")).strip().lower()
        if sampling:
            return sampling
    return "linear"


def _resolve_inference_shader_path(
    *, run_dir: Path, shader_id: str, backend: str, trial_id: str, trial_dir: Path
) -> Path:
    """Resolve the per-trial inference shader for ``trial_id``.

    Each backend writes a per-trial inference shader during the sweep (see the
    ``*_stage.py`` modules) with the trial id in the filename so the correct,
    hardcoded model is used and slang's shader cache can't bind the wrong trial.
    We require that exact per-trial shader and raise if it is missing — we never
    fall back to a shared/generic shader, which would risk rendering the wrong
    model (and visible artifacts).
    """
    shaders_dir = run_dir / "shaders"

    if backend == "lut":
        sampling = _read_lut_sampling(trial_dir)
        per_trial = shaders_dir / f"{shader_id}_lut_infer_{sampling}_{trial_id}.slang"
    elif backend == "pysr":
        per_trial = shaders_dir / f"{shader_id}_pysr_infer_{trial_id}.slang"
    else:  # mlp
        per_trial = shaders_dir / f"{shader_id}_infer_{trial_id}.slang"

    if per_trial.is_file():
        return per_trial

    raise FileNotFoundError(
        f"No per-trial {backend} inference shader for trial '{trial_id}': "
        f"{per_trial}. Refusing to fall back to a shared/generic shader."
    )


def load_run_render_context(
    run_dir: Path | str,
    *,
    trial_id: str | None = None,
    render_width: int | None = None,
    render_height: int | None = None,
) -> RunRenderContext:
    run_root = Path(run_dir)

    summary = _read_json(run_root / "summary.json")
    resolved_config = _read_json(run_root / "resolved_config.json")

    shader_id = str(summary.get("shader_id", ""))
    if not shader_id:
        raise ValueError("summary.json does not contain shader_id")

    backend = (
        str(
            summary.get(
                "backend", resolved_config.get("optimization", {}).get("backend", "")
            )
        )
        .strip()
        .lower()
    )
    if not backend:
        raise ValueError("Could not resolve backend from summary/config")

    target_function = str(
        summary.get("target_function", resolved_config.get("target_function", ""))
    )

    default_width, default_height = _resolve_default_render_size(resolved_config)
    width = int(render_width) if render_width is not None else default_width
    height = int(render_height) if render_height is not None else default_height

    resolved_trial_id = _resolve_trial_id(summary, trial_id)
    # Trial directories are named exactly as the trial id (e.g. "trial_0002",
    # "trial_pysr_0000"). Older runs used a bare hash id with a "trial_" prefix
    # on the directory, so fall back to that for backward compatibility.
    trials_root = run_root / "sweep" / "trials"
    trial_dir = trials_root / resolved_trial_id
    if not trial_dir.is_dir():
        legacy_dir = trials_root / f"trial_{resolved_trial_id}"
        if legacy_dir.is_dir():
            trial_dir = legacy_dir
        else:
            raise FileNotFoundError(f"Trial directory not found: {trial_dir}")

    trajectory_uniforms = _load_trajectory_from_resolved_config(
        resolved_config=resolved_config,
        run_dir=run_root,
        width=width,
        height=height,
    )

    shader_config, shader_dir = validate_shader_assets(shader_id)
    canonical_shader_path = shader_config.get_slang_path()
    inference_shader_path = _resolve_inference_shader_path(
        run_dir=run_root,
        shader_id=shader_id,
        backend=backend,
        trial_id=resolved_trial_id,
        trial_dir=trial_dir,
    )

    return RunRenderContext(
        run_dir=run_root,
        run_id=str(summary.get("run_id", run_root.name)),
        shader_id=shader_id,
        target_function=target_function,
        backend=backend,
        trial_id=resolved_trial_id,
        trial_dir=trial_dir,
        render_width=width,
        render_height=height,
        trajectory_uniforms=trajectory_uniforms,
        shader_config=shader_config,
        shader_dir=shader_dir,
        canonical_shader_path=canonical_shader_path,
        inference_shader_path=inference_shader_path,
    )
