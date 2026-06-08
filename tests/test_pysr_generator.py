"""Tests for ShaderVariantGenerator.generate_pysr_inference.

String-level (no compile / no GPU): builds a FunctionInfo by hand and checks the
generated shader substitutes the target body with the PySR expressions.
"""

from __future__ import annotations

from pathlib import Path

from shader_parsing.generator import ShaderVariantGenerator
from shader_parsing.types import FunctionInfo, ParamInfo


_SOURCE = """\
// a tiny shader
float sdSphere(float3 p, float s) {
    return length(p) - s;
}

float4 mainImage(float2 fragCoord) {
    return float4(sdSphere(float3(fragCoord, 0.0), 1.0));
}
"""


def _sdsphere_info() -> FunctionInfo:
    return FunctionInfo(
        name="sdSphere",
        params=[ParamInfo("p", "float3"), ParamInfo("s", "float")],
        return_type="float",
    )


def test_scalar_output_substitution(tmp_path: Path) -> None:
    src = tmp_path / "shader.slang"
    src.write_text(_SOURCE, encoding="utf-8")
    out = tmp_path / "shader_pysr_infer_trial_pysr_0001.slang"

    info = _sdsphere_info()
    gen = ShaderVariantGenerator()
    gen.generate_pysr_inference(
        src, info, out, output_expressions=["sqrt(x0*x0 + x1*x1 + x2*x2) - x3"]
    )

    text = out.read_text(encoding="utf-8")
    # Inputs are declared as x0..x3 in expand_inputs() order (p.x,p.y,p.z,s).
    assert "float x0 = p.x;" in text
    assert "float x1 = p.y;" in text
    assert "float x2 = p.z;" in text
    assert "float x3 = s;" in text
    # The expression lands in the _out array and is returned.
    assert "float _out[1] = { sqrt(x0*x0 + x1*x1 + x2*x2) - x3 };" in text
    assert "float _result = _out[0];" in text
    assert "return _result;" in text
    # Original body is gone; the caller (mainImage) is preserved.
    assert "length(p) - s" not in text
    assert "mainImage" in text
    # Trial id is in the filename (cache-safe distinct module).
    assert "trial_pysr_0001" in out.name


def test_wrong_expression_count_raises(tmp_path: Path) -> None:
    src = tmp_path / "shader.slang"
    src.write_text(_SOURCE, encoding="utf-8")
    out = tmp_path / "out.slang"
    info = _sdsphere_info()  # total_output_floats == 1
    gen = ShaderVariantGenerator()
    try:
        gen.generate_pysr_inference(src, info, out, output_expressions=["x0", "x1"])
    except ValueError as exc:
        assert "output expression" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for mismatched expression count")


def test_vector_output_unpacks_components(tmp_path: Path) -> None:
    src_text = """\
float3 shade(float2 uv) {
    return float3(uv, 0.0);
}
"""
    src = tmp_path / "shader.slang"
    src.write_text(src_text, encoding="utf-8")
    out = tmp_path / "out_pysr_infer_trial_pysr_0000.slang"

    info = FunctionInfo(
        name="shade",
        params=[ParamInfo("uv", "float2")],
        return_type="float3",
    )
    gen = ShaderVariantGenerator()
    gen.generate_pysr_inference(
        src, info, out, output_expressions=["x0", "x1", "x0*x1"]
    )

    text = out.read_text(encoding="utf-8")
    assert "float x0 = uv.x;" in text
    assert "float x1 = uv.y;" in text
    assert "float _out[3] = { x0, x1, x0*x1 };" in text
    assert "float3 _result = float3(_out[0], _out[1], _out[2]);" in text
