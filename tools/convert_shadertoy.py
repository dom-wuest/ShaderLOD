#!/usr/bin/env python3
"""Shadertoy GLSL -> Slang converter.

This module provides both a script-friendly API and helpers used by the CLI.
The converter uses a GLSL -> SPIR-V -> HLSL pipeline and then adapts generated
HLSL into a Slang file with project-specific entry points.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_TOOLS = ("glslangValidator", "spirv-cross", "slangc")
SUPPORTED_SAMPLER_TYPES = {
    "texture": "sampler2D",
    "2d": "sampler2D",
    "texture2d": "sampler2D",
    "tex2d": "sampler2D",
    "buffer": "sampler2D",
    "video": "sampler2D",
    "keyboard": "sampler2D",
    "cubemap": "samplerCube",
    "cube": "samplerCube",
    "texturecube": "samplerCube",
    "volume": "sampler3D",
}

VERTEX_BOILERPLATE = """struct PC {
    float3 iResolution;
    float4 iMouse;
    float iTime;
    int iFrame;
};
ConstantBuffer<PC> pc;

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 position : POSITION) {
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv = position * 0.5 + 0.5;
    return output;
}
"""

FRAGMENT_WRAPPER = """
[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 fragCoord = input.uv * pc.iResolution.xy;
    float4 fragColor;
    mainImage(fragColor, fragCoord);
    // Match Shadertoy-style display transfer expected by many shaders in this renderer path.
    fragColor.rgb = pow(max(fragColor.rgb, 0.0f), 2.2f.xxx);
    return fragColor;
}
"""


@dataclass
class RenderPassResult:
    index: int
    pass_type: str
    pass_name: str
    output_path: Path
    warnings: list[str] = field(default_factory=list)


@dataclass
class ShaderConversionResult:
    shader_id: str
    shader_name: str
    username: str
    url: str
    source_json: Path
    output_dir: Path
    renderpasses: list[RenderPassResult]
    warnings: list[str] = field(default_factory=list)


class ConversionError(RuntimeError):
    """Raised for conversion failures with contextual messages."""


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def require_tools() -> None:
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing:
        raise ConversionError(f"Missing required tool(s): {', '.join(missing)}")


def find_shader_jsons(input_path: Path) -> list[Path]:
    """Resolve one or more `shader.json` files from a file or directory input."""
    if input_path.is_file():
        return [input_path]

    if not input_path.is_dir():
        raise ConversionError(f"Input path does not exist: {input_path}")

    candidates: list[Path] = []
    direct = input_path / "shader.json"
    if direct.exists():
        candidates.append(direct)

    candidates.extend(sorted(input_path.glob("*/shader.json")))

    # Preserve order while removing duplicates.
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(path)

    if not deduped:
        raise ConversionError(f"No shader.json files found under: {input_path}")

    return deduped


def _extract_generated_uniform_symbols(hlsl_text: str) -> dict[str, str]:
    mapping = {}
    for suffix, target in (
        ("iResolution", "pc.iResolution"),
        ("iMouse", "pc.iMouse"),
        ("iTime", "pc.iTime"),
        ("iFrame", "pc.iFrame"),
    ):
        match = re.search(rf"\b\w+\s+(\w+_{suffix})\b", hlsl_text)
        if not match:
            raise ConversionError(
                f"Could not find generated uniform symbol for {suffix}"
            )
        mapping[match.group(1)] = target
    return mapping


def _sanitize_slang_identifiers(code: str) -> str:
    """Rename identifiers that are legal in HLSL but reserved in Slang/C++."""
    rename_map = {
        "new": "new_",
    }
    for old, new in rename_map.items():
        code = re.sub(rf"\b{re.escape(old)}\b", new, code)
    return code


def _strip_hlsl_register_bindings(code: str) -> str:
    """Remove HLSL register bindings (for example `: register(t1)`) for Slang."""
    return re.sub(
        r"\s*:\s*register\(\s*[tusb]\d+\s*(?:,\s*space\d+\s*)?\)",
        "",
        code,
    )


def _strip_glsl_comments(glsl_text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", glsl_text, flags=re.S)
    return re.sub(r"//.*?$", "", no_block, flags=re.M)


def _convert_glsl_expr_to_slang(expr: str) -> str:
    token_map = {
        "vec2": "float2",
        "vec3": "float3",
        "vec4": "float4",
        "ivec2": "int2",
        "ivec3": "int3",
        "ivec4": "int4",
        "uvec2": "uint2",
        "uvec3": "uint3",
        "uvec4": "uint4",
        "bvec2": "bool2",
        "bvec3": "bool3",
        "bvec4": "bool4",
        "mat2": "float2x2",
        "mat3": "float3x3",
        "mat4": "float4x4",
    }
    for src, dst in token_map.items():
        expr = re.sub(rf"\b{re.escape(src)}\b", dst, expr)
    return expr.strip()


def _split_top_level_commas(s: str) -> list[str]:
    """Split `s` on commas that are not inside parentheses."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current))
    return parts


def _extract_global_initializers(glsl_text: str) -> dict[str, str]:
    """Extract top-level GLSL global variable initializers."""
    cleaned = _strip_glsl_comments(glsl_text)
    # Preprocessor directives have no semicolon terminator and contaminate the
    # next real statement if left in place — strip them before scanning.
    cleaned = re.sub(r"^\s*#[^\n]*", "", cleaned, flags=re.M)

    statements: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in cleaned:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                # The closing brace ends a block; discard any partial buffer so
                # the first declaration after the block isn't contaminated.
                buf = []
            continue  # never add } itself to buf
        if depth == 0:
            buf.append(ch)
            if ch == ";":
                stmt = "".join(buf).strip()
                if stmt:
                    statements.append(stmt)
                buf = []
        elif buf:
            buf = []

    initializers: dict[str, str] = {}
    # Match `[const] type vars... ;` where vars may be a comma-separated list.
    decl_re = re.compile(
        r"^(?:const\s+)?"
        r"(?P<type>[A-Za-z_]\w*)\s+"
        r"(?P<vars>.+)\s*;$",
        flags=re.S,
    )
    skip_types = {"uniform", "in", "out", "void", "struct"}
    for stmt in statements:
        match = decl_re.match(stmt)
        if not match:
            continue
        decl_type = match.group("type")
        if decl_type in skip_types:
            continue
        for part in _split_top_level_commas(match.group("vars")):
            part = part.strip()
            if "=" not in part:
                continue
            name, _, expr = part.partition("=")
            name = name.strip()
            expr = expr.strip()
            if not re.match(r"^[A-Za-z_]\w*$", name):
                continue
            initializers[name] = _convert_glsl_expr_to_slang(expr)
    return initializers


def _inline_constant_statics(code: str) -> str:
    """Remove static globals that are never mutated and inline their values at each use site.

    Only non-array, single-line-initializer statics are considered.  Array statics
    (name followed by [...] before the =) and multi-line initializers are left alone.
    """
    static_re = re.compile(
        r"^[ \t]*static\s+(?:const\s+)?[A-Za-z_]\w*\s+(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<expr>[^;\n]+);\s*$",
        flags=re.M,
    )

    # Regex that matches any mutation of an identifier: assignment, compound
    # assignment, or pre/post increment/decrement.
    def _mutation_re(name: str) -> re.Pattern[str]:
        n = re.escape(name)
        return re.compile(
            rf"\b{n}\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)"
            rf"|\b{n}\s*(?:\+\+|--)"
            rf"|(?:\+\+|--)\s*\b{n}\b"
        )

    # Collect candidates in declaration order (we need their spans).
    candidates: list[tuple[str, str, int, int]] = []  # name, expr, start, end
    for m in static_re.finditer(code):
        candidates.append(
            (m.group("name"), m.group("expr").strip(), m.start(), m.end())
        )

    if not candidates:
        return code

    readonly: dict[str, str] = {}
    for name, expr, start, end in candidates:
        rest = code[:start] + code[end:]
        if not _mutation_re(name).search(rest):
            readonly[name] = expr

    if not readonly:
        return code

    # Remove declarations in reverse order so earlier spans stay valid.
    spans_to_remove = sorted(
        ((start, end) for name, _expr, start, end in candidates if name in readonly),
        reverse=True,
    )
    for start, end in spans_to_remove:
        code = code[:start] + code[end:]

    # Inline values.  Wrap every expression in parens so operator precedence is
    # preserved regardless of context.  Brace-initializer expressions (struct/array
    # literals) must not be wrapped — ({...}) is invalid in Slang.
    for name, expr in readonly.items():
        replacement = expr if expr.strip().startswith("{") else f"({expr})"
        code = re.sub(rf"\b{re.escape(name)}\b", lambda _m, r=replacement: r, code)

    return code


def _inject_missing_static_initializers(
    code: str, initializers: dict[str, str], warnings: list[str]
) -> str:
    """Inject source GLSL initializers into static declarations missing one."""
    injected_names: set[str] = set()

    def _repl(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        name = match.group("name")
        if name not in initializers:
            return match.group(0)
        injected_names.add(name)
        return f"{prefix}{name} = {initializers[name]};"

    static_decl_re = re.compile(
        r"^(?P<prefix>\s*static\s+[A-Za-z_]\w*(?:\s*<[^>]+>)?\s+)(?P<name>[A-Za-z_]\w*)\s*;\s*$",
        flags=re.M,
    )
    updated = static_decl_re.sub(_repl, code)

    unused = sorted(
        name
        for name in initializers
        if name not in injected_names and re.search(rf"\b{re.escape(name)}\b", code)
    )
    if unused:
        warnings.append(
            f"Could not inject initializer for: {', '.join(unused[:8])}"
            + ("..." if len(unused) > 8 else "")
        )
    return updated


def _channel_declarations(
    inputs: list[dict[str, Any]], warnings: list[str]
) -> list[str]:
    """Create GLSL channel declarations from renderpass inputs.

    Unsupported input types are mapped to sampler2D as a compatibility fallback,
    and a warning is attached.
    """
    selected: dict[int, tuple[str, str]] = {}

    for inp in inputs:
        channel = inp.get("channel")
        raw_type = inp.get("ctype")
        if raw_type is None:
            raw_type = inp.get("type")
        ctype = str(raw_type).strip().lower() if raw_type is not None else ""
        if channel is None:
            warnings.append(f"Input without channel index encountered: ctype={ctype!r}")
            continue
        if not isinstance(channel, int):
            warnings.append(f"Non-integer channel index ignored: channel={channel!r}")
            continue

        if ctype in SUPPORTED_SAMPLER_TYPES:
            sampler = SUPPORTED_SAMPLER_TYPES[ctype]
        else:
            sampler = "sampler2D"
            warnings.append(
                f"Unsupported input type '{ctype}' for iChannel{channel}; using sampler2D fallback."
            )

        if channel in selected:
            prev_type = selected[channel][0]
            if prev_type != ctype:
                warnings.append(
                    f"Conflicting input types on iChannel{channel} ({prev_type} vs {ctype}); keeping first."
                )
            continue

        selected[channel] = (ctype, sampler)

    lines = []
    for channel in sorted(selected):
        _, sampler = selected[channel]
        lines.append(
            f"layout(binding={1 + channel}) uniform {sampler} iChannel{channel};"
        )
    return lines


def build_glsl_shim(renderpass: dict[str, Any], warnings: list[str]) -> str:
    """Create compilable GLSL by wrapping Shadertoy code with required globals."""
    pass_code = renderpass.get("code", "")
    if not isinstance(pass_code, str) or not pass_code.strip():
        raise ConversionError("Render pass code is empty")

    prelude = [
        "#version 450",
        "#define HW_PERFORMANCE 0",
        "layout(std140, binding=0) uniform _ShadertoyPC {",
        "    vec3 iResolution;",
        "    vec4 iMouse;",
        "    float iTime;",
        "    int iFrame;",
        "};",
    ]
    prelude.extend(_channel_declarations(renderpass.get("inputs", []), warnings))
    prelude.append("layout(location=0) out vec4 outColor;")

    wrapper = """
void main() {
    mainImage(outColor, gl_FragCoord.xy);
}
"""
    return "\n".join(prelude) + "\n" + pass_code + "\n" + wrapper


def glsl_to_hlsl(glsl_path: Path, spv_path: Path, hlsl_path: Path) -> None:
    spv_res = _run(["glslangValidator", "-V", str(glsl_path), "-o", str(spv_path)])
    if spv_res.returncode != 0:
        raise ConversionError(
            "glslangValidator failed\n"
            f"STDOUT:\n{spv_res.stdout}\nSTDERR:\n{spv_res.stderr}"
        )

    cross_res = _run(["spirv-cross", str(spv_path), "--hlsl", "--shader-model", "50"])
    if cross_res.returncode != 0:
        raise ConversionError(
            "spirv-cross failed\n"
            f"STDOUT:\n{cross_res.stdout}\nSTDERR:\n{cross_res.stderr}"
        )

    hlsl_path.write_text(cross_res.stdout, encoding="utf-8")


def adapt_hlsl_to_slang(
    hlsl_text: str,
    pass_index: int,
    pass_type: str,
    pass_name: str,
    *,
    global_initializers: dict[str, str] | None = None,
    warnings: list[str] | None = None,
) -> str:
    """Adapt SPIRV-Cross HLSL to a Slang source with project-specific entry points."""
    cbuffer_match = re.search(
        r"cbuffer\s+\w+\s*:\s*register\(b0\)\s*\{.*?\};\s*",
        hlsl_text,
        flags=re.S,
    )
    if not cbuffer_match:
        raise ConversionError("Could not locate generated cbuffer block")

    # Remove the cbuffer block but keep everything else: user-defined structs and
    # static const arrays can appear before the cbuffer in the SPIRV-Cross output
    # and must be preserved.  Resource declarations (iChannel textures/samplers)
    # appear after the cbuffer and are kept as well.
    code = hlsl_text[: cbuffer_match.start()] + hlsl_text[cbuffer_match.end() :]
    code = _strip_hlsl_register_bindings(code)

    uniform_map = _extract_generated_uniform_symbols(hlsl_text)
    for src_name, dst_name in uniform_map.items():
        code = re.sub(rf"\b{re.escape(src_name)}\b", dst_name, code)
    code = _sanitize_slang_identifiers(code)
    if global_initializers:
        code = _inject_missing_static_initializers(
            code, global_initializers, warnings or []
        )

    code = re.sub(r"^\s*static\s+float4\s+gl_FragCoord;\s*$", "", code, flags=re.M)
    code = re.sub(r"^\s*static\s+float4\s+outColor;\s*$", "", code, flags=re.M)
    code = re.sub(r"struct\s+SPIRV_Cross_Input\s*\{.*?\};\s*", "", code, flags=re.S)
    code = re.sub(r"struct\s+SPIRV_Cross_Output\s*\{.*?\};\s*", "", code, flags=re.S)
    code = re.sub(r"void\s+frag_main\s*\(\)\s*\{.*?\}\s*", "", code, flags=re.S)
    code = re.sub(
        r"SPIRV_Cross_Output\s+main\s*\([^)]*\)\s*\{.*?\}\s*$",
        "",
        code,
        flags=re.S,
    )

    code = _inline_constant_statics(code)
    code = code.strip()
    header = (
        f"// Generated from Shadertoy render pass {pass_index}: "
        f"type={pass_type}, name={pass_name}\n"
    )
    return header + VERTEX_BOILERPLATE + "\n" + code + "\n" + FRAGMENT_WRAPPER


def validate_slang(slang_path: Path) -> None:
    """Validate that both required entry points compile with slangc."""
    with tempfile.TemporaryDirectory(prefix="shadertoy_slangc_") as td:
        out_vertex = Path(td) / "vertex.spv"
        out_fragment = Path(td) / "fragment.spv"

        for entry, stage, out_path in (
            ("vertex_main", "vertex", out_vertex),
            ("fragment_main", "fragment", out_fragment),
        ):
            res = _run(
                [
                    "slangc",
                    str(slang_path),
                    "-entry",
                    entry,
                    "-stage",
                    stage,
                    "-target",
                    "spirv",
                    "-o",
                    str(out_path),
                ]
            )
            if res.returncode != 0:
                raise ConversionError(
                    f"slangc validation failed for {entry} ({stage})\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )


def convert_shader(
    shader_json_path: Path,
    output_root: Path,
    *,
    validate: bool = True,
    keep_temp: bool = False,
) -> ShaderConversionResult:
    """Convert a single `shader.json` into per-renderpass Slang files.

    Output layout:
      <output_root>/<shader_id>/shader.json
      <output_root>/<shader_id>/renderpass_0.slang
      ...
    """
    require_tools()
    if not shader_json_path.exists():
        raise ConversionError(f"Input file does not exist: {shader_json_path}")

    with shader_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    shader_id = info.get("id") or shader_json_path.parent.name
    shader_name = info.get("name", "")
    username = info.get("username", "")
    url = f"https://www.shadertoy.com/view/{shader_id}"

    renderpasses = data.get("renderpass", [])
    if not isinstance(renderpasses, list) or not renderpasses:
        raise ConversionError(f"No render passes found in {shader_json_path}")

    output_dir = output_root / shader_id
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(shader_json_path, output_dir / "shader.json")

    all_warnings: list[str] = []
    pass_results: list[RenderPassResult] = []

    for idx, renderpass in enumerate(renderpasses):
        pass_type = str(renderpass.get("type", "unknown"))
        pass_name = str(renderpass.get("name", f"Pass {idx}"))
        pass_warnings: list[str] = []

        if pass_type == "sound":
            all_warnings.append(f"pass {idx}: skipped sound pass (not supported)")
            continue

        try:
            glsl_text = build_glsl_shim(renderpass, pass_warnings)

            if keep_temp:
                temp_dir = Path(f"_tmp_{shader_id}")
                temp_dir.mkdir(parents=True, exist_ok=True)
                glsl_path = temp_dir / f"renderpass_{idx}.frag"
                spv_path = temp_dir / f"renderpass_{idx}.spv"
                hlsl_path = temp_dir / f"renderpass_{idx}.hlsl"
                glsl_path.write_text(glsl_text, encoding="utf-8")
                glsl_to_hlsl(glsl_path, spv_path, hlsl_path)
                hlsl_text = hlsl_path.read_text(encoding="utf-8")
            else:
                with tempfile.TemporaryDirectory(
                    prefix=f"shadertoy_{shader_id}_{idx}_"
                ) as td:
                    temp_dir = Path(td)
                    glsl_path = temp_dir / "shader.frag"
                    spv_path = temp_dir / "shader.spv"
                    hlsl_path = temp_dir / "shader.hlsl"
                    glsl_path.write_text(glsl_text, encoding="utf-8")
                    glsl_to_hlsl(glsl_path, spv_path, hlsl_path)
                    hlsl_text = hlsl_path.read_text(encoding="utf-8")

            source_initializers = _extract_global_initializers(
                str(renderpass.get("code", ""))
            )
            slang_text = adapt_hlsl_to_slang(
                hlsl_text,
                idx,
                pass_type,
                pass_name,
                global_initializers=source_initializers,
                warnings=pass_warnings,
            )
            output_path = output_dir / f"renderpass_{idx}.slang"
            output_path.write_text(slang_text, encoding="utf-8")

            if validate:
                validate_slang(output_path)

            pass_results.append(
                RenderPassResult(
                    index=idx,
                    pass_type=pass_type,
                    pass_name=pass_name,
                    output_path=output_path,
                    warnings=pass_warnings.copy(),
                )
            )
            all_warnings.extend([f"pass {idx}: {w}" for w in pass_warnings])
        except ConversionError as exc:
            raise ConversionError(
                f"Failed converting {shader_json_path} pass {idx} "
                f"(type={pass_type}, name={pass_name}): {exc}"
            ) from exc

    return ShaderConversionResult(
        shader_id=shader_id,
        shader_name=shader_name,
        username=username,
        url=url,
        source_json=shader_json_path,
        output_dir=output_dir,
        renderpasses=pass_results,
        warnings=all_warnings,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one or many Shadertoy shader.json files into per-renderpass Slang files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("shadertoys"),
        help="Path to shader.json or a directory containing <id>/shader.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("slangtoys"),
        help="Output root directory for converted shaders.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip slangc entry-point compilation checks.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep intermediate GLSL/SPIR-V/HLSL files in _tmp_<shader_id>/.",
    )
    args = parser.parse_args()

    try:
        shader_jsons = find_shader_jsons(args.input)
    except ConversionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    had_error = False
    for shader_json in shader_jsons:
        try:
            result = convert_shader(
                shader_json,
                args.output,
                validate=not args.no_validate,
                keep_temp=args.keep_temp,
            )
            print(
                "SUCCESS: "
                f"{result.url} | {result.shader_name} by {result.username} | "
                f"passes={len(result.renderpasses)} | warnings={len(result.warnings)} | "
                f"output={result.output_dir}"
            )
            for warning in result.warnings:
                print(f"  WARN: {warning}")
        except ConversionError as exc:
            had_error = True
            print(f"ERROR: {exc}", file=sys.stderr)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
