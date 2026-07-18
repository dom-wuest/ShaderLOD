"""Visualize how often a target shader function is invoked per pixel.

Given a shader-id, a function name, and an ``iTime``, this tool builds an
*instrumented* copy of the shader that counts how many times the target function
runs for each pixel, renders a single frame at the requested time, reads the
per-pixel count buffer back, and writes:

  output/function_invocations/<shader-id>-<target>-<itime>/
    ├── <shader-id>_invocations.slang   the generated shader (for inspection)
    ├── counts.npz                       raw per-pixel counts (image-oriented)
    ├── counts_linear.png                magma, max-normalized
    ├── counts_log.png                   magma, log1p-normalized (low-count detail)
    └── frame.png                        the rendered RGBA frame at that iTime

Instrumentation strategy (mirrors the rename-and-wrap pattern in
``shader_parsing.generator.generate_data_collection`` but is entirely local to
this tool — no pipeline code is modified):

  * A per-invocation ``static uint g_invocation_count`` global.
  * The target function's definition is renamed to ``_<name>_orig`` and a
    wrapper with the original name bumps the counter, then calls the original.
    All existing call-sites therefore hit the counting wrapper.
  * ``mainImage`` is renamed to ``_mainImage_orig`` and wrapped so the counter is
    zeroed before the pixel is shaded and, afterwards, written into a
    screen-sized ``RWStructuredBuffer<uint>`` at the pixel's index. Wrapping
    ``mainImage`` (rather than editing it in place) is robust to early returns.

Only invocations reachable from the *image pass* ``mainImage`` are counted.

Usage:
    uv run tools/function_invocations.py <shader-id> <function> --time <t>

Examples:
    uv run tools/function_invocations.py fcf3zH lightOD --time 10.0
    uv run tools/function_invocations.py fcf3zH lightOD --time 3.5 --width 1920 --height 1080
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional


import numpy as np
import slangpy as spy

from adapter.RenderAttachment import RenderAttachment
from pipeline.runtime import build_device, close_device
from pipeline.shader_check import validate_shader_assets
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from shader_parsing.generator import (
    _find_function_extent,
    _find_param_list_bounds,
    _split_params,
)
from shader_parsing.parser import ShaderParser

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "output" / "function_invocations"


# ---------------------------------------------------------------------------
# Shader instrumentation (local to this tool — does not touch pipeline code)
# ---------------------------------------------------------------------------

_COUNT_BUFFER_FIELD = "g_invocation_counts"
_COUNT_GLOBAL = "g_invocation_count"


def _last_identifier(param: str) -> str:
    """Return the parameter name (last identifier) of a Slang param decl."""
    idents = re.findall(r"[A-Za-z_]\w*", param)
    if not idents:
        raise ValueError(f"Could not parse a parameter name from '{param}'")
    return idents[-1]


def _rename_and_wrap_target(source: str, target: "object") -> str:
    """Rename the target's definition and inject a counting wrapper after it."""
    name = target.name  # type: ignore[attr-defined]
    extent = _find_function_extent(source, name)
    if extent is None:
        raise ValueError(f"Could not locate definition of '{name}' in the shader.")
    start, end = extent

    orig_text = source[start:end]
    renamed = re.sub(r"\b" + re.escape(name) + r"\b", f"_{name}_orig", orig_text)

    params = list(target.params)  # type: ignore[attr-defined]
    ret = target.return_type  # type: ignore[attr-defined]
    param_decl = ", ".join(str(p) for p in params)
    arg_names = ", ".join(p.name for p in params)

    lines = [
        f"{ret} {name}({param_decl}) {{",
        f"    {_COUNT_GLOBAL} = {_COUNT_GLOBAL} + 1u;",
    ]
    if ret == "void":
        lines.append(f"    _{name}_orig({arg_names});")
    else:
        lines.append(f"    {ret} _r = _{name}_orig({arg_names});")
        lines.append("    return _r;")
    lines.append("}")
    wrapper = "\n".join(lines)

    return (
        source[:start]
        + renamed
        + "\n\n// --- invocation-count wrapper (auto-generated) ---\n"
        + wrapper
        + "\n"
        + source[end:]
    )


def _rename_and_wrap_main_image(source: str) -> str:
    """Rename ``mainImage`` and inject a wrapper that zeroes/writes the counter."""
    extent = _find_function_extent(source, "mainImage")
    if extent is None:
        raise ValueError(
            "Could not locate 'mainImage' in the shader. This tool assumes the "
            "project's Shadertoy convention (a 'mainImage' image-pass entry point)."
        )
    start, end = extent
    orig_text = source[start:end]

    open_p, close_p = _find_param_list_bounds(orig_text, "mainImage")
    params_text = orig_text[open_p + 1 : close_p]
    param_list = [p for p in _split_params(params_text) if p.strip()]
    if len(param_list) < 2:
        raise ValueError(
            f"Expected 'mainImage' to take (out color, in fragCoord); got "
            f"'{params_text.strip()}'."
        )
    color_name = _last_identifier(param_list[0])
    frag_name = _last_identifier(param_list[1])

    renamed = re.sub(r"\bmainImage\b", "_mainImage_orig", orig_text)

    wrapper = (
        f"void mainImage({params_text}) {{\n"
        f"    {_COUNT_GLOBAL} = 0u;\n"
        f"    _mainImage_orig({color_name}, {frag_name});\n"
        "    uint _w = uint(pc.iResolution.x);\n"
        "    uint _h = uint(pc.iResolution.y);\n"
        f"    uint _px = min(uint({frag_name}.x), _w - 1u);\n"
        f"    uint _py = min(uint({frag_name}.y), _h - 1u);\n"
        f"    {_COUNT_BUFFER_FIELD}[_py * _w + _px] = {_COUNT_GLOBAL};\n"
        "}"
    )

    return (
        source[:start]
        + renamed
        + "\n\n// --- invocation-count mainImage wrapper (auto-generated) ---\n"
        + wrapper
        + "\n"
        + source[end:]
    )


def build_instrumented_shader(source: str, target: "object") -> str:
    """Return the instrumented shader source for per-pixel invocation counting."""
    globals_block = (
        "// --- invocation-count globals (auto-generated) ---\n"
        f"static uint {_COUNT_GLOBAL} = 0u;\n"
        f"RWStructuredBuffer<uint> {_COUNT_BUFFER_FIELD};\n\n"
    )
    result = _rename_and_wrap_target(source, target)
    result = _rename_and_wrap_main_image(result)
    return globals_block + result


# ---------------------------------------------------------------------------
# GPU count buffer + attachment
# ---------------------------------------------------------------------------


class _CountBufferAttachment(RenderAttachment):
    """Bind the per-pixel count buffer to the shader's ``g_invocation_counts``."""

    def __init__(self, buffer: spy.Buffer) -> None:
        self.buffer = buffer

    def attach(self, cursor: spy.ShaderCursor) -> None:
        if not cursor.has_field(_COUNT_BUFFER_FIELD):
            raise ValueError(
                f"Shader is missing the '{_COUNT_BUFFER_FIELD}' buffer field; "
                "instrumentation did not apply as expected."
            )
        cursor[_COUNT_BUFFER_FIELD] = self.buffer


def _create_count_buffer(device: spy.Device, num_pixels: int) -> spy.Buffer:
    return device.create_buffer(
        usage=spy.BufferUsage.shader_resource
        | spy.BufferUsage.shared
        | spy.BufferUsage.unordered_access,
        element_count=num_pixels,
        struct_size=4,
        label="InvocationCounts",
        data=np.zeros(num_pixels, dtype=np.uint32),
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _magma_rgb(normalized: np.ndarray) -> np.ndarray:
    """Map a [0,1] scalar array to uint8 RGB via matplotlib's magma colormap.

    Mirrors the two-liner in ``src/dashboard/images.py`` (``_apply_magma``);
    replicated here to keep the tool self-contained.
    """
    from matplotlib import cm  # local import: matplotlib is heavy

    rgb = cm.magma(np.clip(normalized, 0.0, 1.0))[:, :, :3]
    return (rgb * 255.0).astype(np.uint8)


def _save_png(rgb_uint8: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(rgb_uint8, "RGB").save(path)


def _write_outputs(
    out_dir: Path,
    *,
    counts: np.ndarray,
    frame_rgb: np.ndarray,
    itime: float,
    width: int,
    height: int,
) -> None:
    np.savez_compressed(
        out_dir / "counts.npz",
        counts=counts,
        iTime=np.float32(itime),
        width=np.int32(width),
        height=np.int32(height),
    )

    cmax = float(counts.max())
    linear = counts.astype(np.float64) / cmax if cmax > 0 else counts.astype(np.float64)
    _save_png(_magma_rgb(linear), out_dir / "counts_linear.png")

    logc = np.log1p(counts.astype(np.float64))
    lmax = float(logc.max())
    log_norm = logc / lmax if lmax > 0 else logc
    _save_png(_magma_rgb(log_norm), out_dir / "counts_log.png")

    _save_png(frame_rgb, out_dir / "frame.png")


def _frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert a render-target readback (H, W, 4 float) to uint8 RGB."""
    rgb = np.clip(np.asarray(frame)[:, :, :3], 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(
    *,
    shader_id: str,
    function: str,
    itime: float,
    width: int,
    height: int,
    iframe: int,
    output_root: Path,
) -> Path:
    shader_config, shader_dir = validate_shader_assets(shader_id)
    canonical_path = shader_config.get_slang_path()

    out_dir = output_root / f"{shader_id}-{function}-{itime:g}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device: Optional[spy.Device] = None
    renderer = None
    try:
        device = build_device(include_paths=[shader_dir])

        parser = ShaderParser(device, canonical_path)
        target = parser.get_function_info(function)
        if target is None:
            available = ", ".join(fi.name for fi in parser.list_functions())
            raise SystemExit(
                f"ERROR: function '{function}' not found in shader '{shader_id}'.\n"
                f"Available functions: {available}"
            )

        source = Path(canonical_path).read_text(encoding="utf-8")
        instrumented = build_instrumented_shader(source, target)
        shader_path = out_dir / f"{shader_id}_invocations.slang"
        shader_path.write_text(instrumented, encoding="utf-8")

        renderer = create_renderer_from_config(
            device,
            shader_config,
            width,
            height,
            slang_path_override=shader_path,
        )

        count_buffer = _create_count_buffer(device, width * height)
        renderer.attach(_CountBufferAttachment(count_buffer))

        renderer.render(
            {
                "iTime": float(itime),
                "iFrame": int(iframe),
                "iResolution": spy.float3(float(width), float(height), 1.0),
                "iMouse": spy.float4(0.0, 0.0, 0.0, 0.0),
            }
        )
        device.wait()

        counts = (
            count_buffer.to_numpy()
            .view(np.uint32)[: width * height]
            .reshape(height, width)
        )
        # The shader indexes by fragCoord.y (Shadertoy bottom-left origin), so
        # flip to standard top-left image orientation to match the frame PNG.
        counts = np.flipud(counts).copy()

        frame_rgb = _frame_to_rgb(renderer.render_texture.to_numpy())

        _write_outputs(
            out_dir,
            counts=counts,
            frame_rgb=frame_rgb,
            itime=itime,
            width=width,
            height=height,
        )
    finally:
        if renderer is not None:
            try:
                renderer.cleanup()
            except Exception:  # noqa: BLE001 — cleanup must not mask real errors
                pass
        close_device(device)

    nonzero = int((counts > 0).sum())
    print(
        f"Function '{function}' invocations per pixel @ iTime={itime:g} "
        f"({width}x{height}):\n"
        f"  min={int(counts.min())}  max={int(counts.max())}  "
        f"mean={counts.mean():.3f}  nonzero_pixels={nonzero:,}/{counts.size:,}\n"
        f"  -> {out_dir}"
    )
    return out_dir


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visualize per-pixel invocation counts of a target shader function.",
    )
    parser.add_argument("shader_id", type=str, help="Shader id (slangtoys/<id>/).")
    parser.add_argument("function", type=str, help="Target function name to count.")
    parser.add_argument(
        "--time",
        type=float,
        required=True,
        dest="itime",
        help="iTime value to render at.",
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Render width (default 1280)."
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Render height (default 720)."
    )
    parser.add_argument(
        "--iframe", type=int, default=0, help="iFrame uniform (default 0)."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help="Output root dir (default: output/function_invocations).",
    )
    args = parser.parse_args(argv)

    if args.width <= 0 or args.height <= 0:
        print("ERROR: --width and --height must be positive.", file=sys.stderr)
        return 2

    run(
        shader_id=args.shader_id,
        function=args.function,
        itime=args.itime,
        width=args.width,
        height=args.height,
        iframe=args.iframe,
        output_root=args.output_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
