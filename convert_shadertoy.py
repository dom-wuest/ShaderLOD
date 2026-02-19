"""CLI for converting Shadertoy shader.json files to Slang renderpass files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.shadertoy_converter import ConversionError, convert_shader, find_shader_jsons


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
