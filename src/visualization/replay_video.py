"""High-level orchestration for replaying a persisted trial as video."""

from __future__ import annotations

from pathlib import Path

import slangpy as spy

from pipeline.runtime import build_device
from renderer import ComparisonVideoRenderer, ErrorMode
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
