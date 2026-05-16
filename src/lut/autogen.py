"""Generate lut_initializer_autogen.h for a given LUTBufferConfig.

The header defines everything needed to use a LUT in a Slang shader:

  import lut;                         // lut.slang helpers (must come before #include)
  #include "lut_initializer_autogen.h"

  float example(float3 pos) {
      float input[3] = { pos.x, pos.y, pos.z };
      NORM(input);                     // in-place normalize to [0,1]
      LUT_TYPE lut = LUT_INITIALIZER;
      float output[3];
      lut.lookup(input, output);
      return output[0];
  }

The generated header contains:
  - #defines for LUT_INPUT_DIM, LUT_OUTPUT_DIM, LUT_NUM_TEXTURES, LUT_RES_i
  - Global texture binding declarations of the correct type
  - SamplerState lut_sampler
  - Domain constants (lo, hi per dimension)
  - struct LUTSampler { void lookup(float[N_IN] coords, out float[N_OUT] result) { ... } }
  - #define LUT_TYPE LUTSampler
  - #define LUT_INITIALIZER {}
  - void _lut_norm_inplace(inout float[N] x) { ... }
  - #define NORM(x) _lut_norm_inplace(x)
"""

from __future__ import annotations

import math
from pathlib import Path

from lut.buffer import LUTBufferConfig

_CHANNELS = 4
_SWIZZLE = ("x", "y", "z", "w")


def _flit(v: float) -> str:
    """Format a float as a valid Slang literal (always has decimal point + 'f' suffix)."""
    s = f"{v:.8g}"
    if "." not in s and "e" not in s:
        s += ".0"
    return s + "f"


def _tex_type(input_dim: int) -> str:
    if input_dim <= 2:
        return "Texture2D<float4>"
    if input_dim == 3:
        return "Texture3D<float4>"
    return "Texture2DArray<float4>"  # 4D or 5D


def _emit_lookup_body(cfg: LUTBufferConfig, num_textures: int) -> list[str]:
    """Emit the lines inside the lookup() method."""
    lines: list[str] = []
    res = cfg.resolutions
    n_in = cfg.input_dim
    n_out = cfg.output_dim

    # Sample each texture group
    for t in range(num_textures):
        if cfg.input_dim == 1:
            lines.append(
                f"    float4 _s{t} = lut_textures[{t}].SampleLevel("
                "lut_sampler, float2(coords[0], 0.5), 0.0);"
            )
        elif cfg.input_dim == 2:
            lines.append(
                f"    float4 _s{t} = lut_textures[{t}].SampleLevel("
                "lut_sampler, float2(coords[0], coords[1]), 0.0);"
            )
        elif cfg.input_dim == 3:
            lines.append(
                f"    float4 _s{t} = lut_textures[{t}].SampleLevel("
                "lut_sampler, float3(coords[0], coords[1], coords[2]), 0.0);"
            )
        elif cfg.input_dim == 4:
            lines.append(
                f"    float _f2_{t} = max(coords[2] * (float){res[2]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f3_{t} = max(coords[3] * (float){res[3]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float4 _s{t} = _lut_lerp4d(lut_textures[{t}], lut_sampler,"
                f" float2(coords[0], coords[1]),"
                f" _f2_{t}, _f3_{t}, {res[2]}, {res[3]});"
            )
        elif cfg.input_dim == 5:
            lines.append(
                f"    float _f2_{t} = max(coords[2] * (float){res[2]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f3_{t} = max(coords[3] * (float){res[3]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f4_{t} = max(coords[4] * (float){res[4]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float4 _s{t} = _lut_lerp5d(lut_textures[{t}], lut_sampler,"
                f" float2(coords[0], coords[1]),"
                f" _f2_{t}, _f3_{t}, _f4_{t}, {res[2]}, {res[3]}, {res[4]});"
            )
        else:  # 6D
            lines.append(
                f"    float _f2_{t} = max(coords[2] * (float){res[2]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f3_{t} = max(coords[3] * (float){res[3]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f4_{t} = max(coords[4] * (float){res[4]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float _f5_{t} = max(coords[5] * (float){res[5]} - 0.5, 0.0);"
            )
            lines.append(
                f"    float4 _s{t} = _lut_lerp6d(lut_textures[{t}], lut_sampler,"
                f" float2(coords[0], coords[1]),"
                f" _f2_{t}, _f3_{t}, _f4_{t}, _f5_{t},"
                f" {res[2]}, {res[3]}, {res[4]}, {res[5]});"
            )

    # Extract channels into out result parameter
    for ch in range(n_out):
        t = ch // _CHANNELS
        sw = _SWIZZLE[ch % _CHANNELS]
        lines.append(f"    result[{ch}] = _s{t}.{sw};")
    return lines


class LUTAutoGen:
    """Generate ``lut_initializer_autogen.h`` for a given LUTBufferConfig."""

    def header_text(self, config: LUTBufferConfig) -> str:
        """Return the autogen header as a string without writing to disk."""
        cfg = config
        n_in = cfg.input_dim
        n_out = cfg.output_dim
        num_tex = math.ceil(n_out / _CHANNELS)
        res = cfg.resolutions

        lines: list[str] = [
            "// Auto-generated by LUTAutoGen — do not edit by hand.",
            f"#define LUT_INPUT_DIM  {n_in}",
            f"#define LUT_OUTPUT_DIM {n_out}",
            f"#define LUT_NUM_TEXTURES {num_tex}",
            "",
        ]

        for i, r in enumerate(res):
            lines.append(f"#define LUT_RES_{i} {r}")
        lines.append("")

        tex_type = _tex_type(n_in)
        lines.append(f"{tex_type} lut_textures[{num_tex}];")
        lines.append("SamplerState lut_sampler;")
        lines.append("")

        lo_vals = ", ".join(_flit(lo) for lo, _ in cfg.in_domain)
        hi_vals = ", ".join(_flit(hi) for _, hi in cfg.in_domain)
        lines.append(f"static const float LUT_DOMAIN_LO[{n_in}] = {{ {lo_vals} }};")
        lines.append(f"static const float LUT_DOMAIN_HI[{n_in}] = {{ {hi_vals} }};")
        lines.append("")

        lookup_body = _emit_lookup_body(cfg, num_tex)
        lines.append("struct LUTSampler")
        lines.append("{")
        lines.append(
            f"    void lookup(float[{n_in}] coords, out float[{n_out}] result)"
        )
        lines.append("    {")
        for l in lookup_body:
            lines.append("    " + l)
        lines.append("    }")
        lines.append("};")
        lines.append("")

        lines.append("#define LUT_TYPE LUTSampler")
        lines.append("#define LUT_INITIALIZER {}")
        lines.append("")

        lines.append(f"void _lut_norm_inplace(inout float x[{n_in}])")
        lines.append("{")
        for i, (lo, hi) in enumerate(cfg.in_domain):
            scale = 1.0 / (hi - lo)
            lines.append(f"    x[{i}] = (x[{i}] - {_flit(lo)}) * {_flit(scale)};")
        lines.append("}")
        lines.append("#define NORM(x) _lut_norm_inplace(x)")
        lines.append("")

        return "\n".join(lines)

    def generate_header(
        self,
        config: LUTBufferConfig,
        output_path: Path | str,
    ) -> Path:
        """Write the autogen header to *output_path*.

        The file can be ``#include``d in any Slang shader that has previously
        executed ``import lut;``.

        Args:
            config:      LUT geometry (dimensions, resolutions, domain).
            output_path: Destination ``.h`` file path.

        Returns:
            The resolved output path.
        """
        output_path = Path(output_path)
        text = self.header_text(config)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        return output_path
