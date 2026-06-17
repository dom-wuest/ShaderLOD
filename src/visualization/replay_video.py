"""High-level orchestration for replaying a persisted trial as video."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import slangpy as spy

from pipeline.runtime import build_device
from renderer import (
    ComparisonVideoRenderer,
    ErrorMode,
    MultiRunComparisonVideoRenderer,
)
from renderer.Renderer import FragmentRenderer
from shader_cfg.ShaderConfigUtils import create_renderer_from_config

from .run_context import RunRenderContext, load_run_render_context
from .surrogates import load_surrogate


def _lut_shaders_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "lut" / "shaders"


def build_canonical_renderer(
    *,
    device: spy.Device,
    ctx: RunRenderContext,
) -> FragmentRenderer:
    return create_renderer_from_config(
        device=device,
        config=ctx.shader_config,
        width=ctx.render_width,
        height=ctx.render_height,
        slang_path_override=ctx.canonical_shader_path,
    )


def build_inference_renderer(
    *,
    device: spy.Device,
    ctx: RunRenderContext,
) -> FragmentRenderer:
    renderer = create_renderer_from_config(
        device=device,
        config=ctx.shader_config,
        width=ctx.render_width,
        height=ctx.render_height,
        slang_path_override=ctx.inference_shader_path,
    )
    surrogate = load_surrogate(
        ctx.backend,
        device=device,
        trial_dir=ctx.trial_dir,
    )
    surrogate.attach(renderer)
    return renderer


def render_run_video(
    *,
    run_path: Path | str,
    trial_id: str | None = None,
    render_width: int | None = None,
    render_height: int | None = None,
    fps: int = 15,
    codec: str = "libx264",
    error_mode: ErrorMode = "squared",
    output_path: Path | str | None = None,
) -> Path:
    ctx = load_run_render_context(
        run_path,
        trial_id=trial_id,
        render_width=render_width,
        render_height=render_height,
    )
    out_path = Path(output_path) if output_path is not None else ctx.default_output_path

    run_shaders_dir = ctx.run_dir / "shaders"
    device = build_device(
        include_paths=[
            ctx.trial_dir,
            ctx.shader_dir,
            run_shaders_dir,
            _lut_shaders_dir(),
        ]
    )

    reference_renderer = build_canonical_renderer(device=device, ctx=ctx)
    inference_renderer = build_inference_renderer(device=device, ctx=ctx)

    print(
        "Rendering run "
        f"{ctx.run_id} (backend={ctx.backend}, trial={ctx.trial_id}) "
        f"to {out_path}"
    )
    print(
        f"Frames: {len(ctx.trajectory_uniforms)} @ {fps} FPS, "
        f"resolution={ctx.render_width}x{ctx.render_height}, error={error_mode}"
    )

    video_renderer = ComparisonVideoRenderer(
        fps=fps,
        codec=codec,
        error_mode=error_mode,
    )
    return video_renderer.render_trajectory_video(
        reference_renderer=reference_renderer,
        inference_renderer=inference_renderer,
        trajectory_uniforms=ctx.trajectory_uniforms,
        output_path=out_path,
    )


def _lerp_uniform(a: dict[str, Any], b: dict[str, Any], frac: float) -> dict[str, Any]:
    """Copy ``a``, linearly interpolating scalar float fields toward ``b`` (e.g. iTime)."""
    out = dict(a)
    for key, av in a.items():
        bv = b.get(key)
        if isinstance(av, float) and isinstance(bv, float):
            out[key] = av + (bv - av) * frac
    return out


def _subdivide_trajectory(
    uniforms: list[dict[str, Any]], multiplier: int
) -> list[dict[str, Any]]:
    """Insert ``multiplier-1`` interpolated frames between each pair of points.

    Yields ``(K-1)*M + 1`` frames for ``K`` input points; the original points
    land at indices ``i*M`` (used to hold per-step measurements).
    """
    m = max(1, int(multiplier))
    if m == 1 or len(uniforms) < 2:
        return [dict(u) for u in uniforms]
    out: list[dict[str, Any]] = []
    for i in range(len(uniforms) - 1):
        for s in range(m):
            out.append(_lerp_uniform(uniforms[i], uniforms[i + 1], s / m))
    out.append(dict(uniforms[-1]))
    return out


def _load_performance_history(trial_dir: Path) -> list[dict[str, Any]]:
    """Per-step timing rows from ``eval_report.json`` (empty if absent/unreadable)."""
    report_path = trial_dir / "eval_report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    history = report.get("performance_history")
    return history if isinstance(history, list) else []


def _hold_per_frame(
    per_step: list[float | None], frame_count: int, multiplier: int
) -> list[float | None]:
    """Expand a per-step value list to per-rendered-frame, holding each step's value.

    Frame ``p`` maps to real step ``p // multiplier`` (clamped), so intermediate
    frames keep the previous real step's measurement until the next real frame.
    """
    if not per_step:
        return [None] * frame_count
    m = max(1, int(multiplier))
    last = len(per_step) - 1
    return [per_step[min(p // m, last)] for p in range(frame_count)]


def render_comparison_video(
    *,
    runs: list[dict[str, Any]],
    reference_name: str = "Reference",
    error_mode: str = "flip",
    steps_multiplier: int = 1,
    fps: int = 15,
    codec: str = "libx264",
    color_correct: bool = True,
    output_path: Path | str,
) -> Path:
    """Render a labeled multi-run comparison video along the evaluation trajectory.

    ``runs`` is a list of ``{"run_path", "trial_id"?, "name"?}`` dicts. The first
    run supplies the shared reference and the trajectory; ``steps_multiplier``
    subdivides that trajectory for smoother motion. Per-frame render durations
    come from each run's ``eval_report.json`` (held across interpolated frames);
    the error is computed on the fly for ``error_mode`` (``abs``/``sqr``/``flip``).
    ``color_correct`` sRGB-encodes the rendered panels to match the image preview.
    """
    if not runs:
        raise ValueError("render_comparison_video requires at least one run")
    out_path = Path(output_path)

    # Run 0 sets the shared render size; every other run is loaded at that size so
    # the reference/inference/error textures line up (and FLIP can compare them).
    ctx0 = load_run_render_context(
        runs[0]["run_path"], trial_id=runs[0].get("trial_id")
    )
    contexts = [ctx0] + [
        load_run_render_context(
            r["run_path"],
            trial_id=r.get("trial_id"),
            render_width=ctx0.render_width,
            render_height=ctx0.render_height,
        )
        for r in runs[1:]
    ]

    # One device whose include paths cover every run's trial + shader dirs.
    include_paths: list[Path] = []
    for ctx in contexts:
        for p in (ctx.trial_dir, ctx.shader_dir, ctx.run_dir / "shaders"):
            if p not in include_paths:
                include_paths.append(p)
    include_paths.append(_lut_shaders_dir())
    device = build_device(include_paths=include_paths)

    reference_renderer = build_canonical_renderer(device=device, ctx=ctx0)
    inference_renderers = [
        build_inference_renderer(device=device, ctx=ctx) for ctx in contexts
    ]

    subdivided = _subdivide_trajectory(ctx0.trajectory_uniforms, steps_multiplier)
    frames = len(subdivided)

    perf0 = _load_performance_history(ctx0.trial_dir)
    reference_ms = _hold_per_frame(
        [row.get("perf/reference/mean_ms") for row in perf0], frames, steps_multiplier
    )
    inference_ms = [
        _hold_per_frame(
            [
                row.get("perf/inference/mean_ms")
                for row in _load_performance_history(ctx.trial_dir)
            ],
            frames,
            steps_multiplier,
        )
        for ctx in contexts
    ]

    run_labels = [str(r.get("name") or ctx.run_id) for r, ctx in zip(runs, contexts)]

    flip_metric = None
    if error_mode == "flip":
        from flip.flip_gpu import FLIPTextureMetricGPU

        flip_metric = FLIPTextureMetricGPU(device)

    print(
        f"Rendering comparison video ({len(contexts)} run(s)) to {out_path}\n"
        f"Frames: {frames} @ {fps} FPS "
        f"(trajectory {len(ctx0.trajectory_uniforms)} × {max(1, int(steps_multiplier))}), "
        f"resolution={ctx0.render_width}x{ctx0.render_height}, error={error_mode}"
    )

    renderer = MultiRunComparisonVideoRenderer(
        fps=fps,
        codec=codec,
        error_mode=error_mode,
        flip_metric=flip_metric,
        color_correct=color_correct,
    )
    return renderer.render(
        reference_renderer=reference_renderer,
        inference_renderers=inference_renderers,
        trajectory_uniforms=subdivided,
        reference_ms=reference_ms,
        inference_ms=inference_ms,
        reference_label=reference_name,
        run_labels=run_labels,
        output_path=out_path,
    )
