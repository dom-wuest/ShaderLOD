"""Parse the target-function signature out of a run's generated shaders.

Kept free of any dashboard/framework imports so it stays unit-testable.
"""

from __future__ import annotations

import re
from typing import Any

from .models import RunData

_SIGNATURE_QUALIFIERS = {
    "const",
    "in",
    "inout",
    "out",
    "uniform",
    "column_major",
    "row_major",
}


def _is_vector_type(type_name: str) -> int:
    match = re.fullmatch(r"(?:float|half|double|int|uint|bool)(?:([2-4]))?", type_name)
    if match is None:
        return 1
    suffix = match.group(1)
    return int(suffix) if suffix else 1


def _signature_details(run: RunData) -> dict[str, Any]:
    shader_dir = run.run_dir / "shaders"
    target_name = run.target_function
    pattern = re.compile(
        rf"^\s*(?P<return>[A-Za-z_][\w<>0-9]*)\s+{re.escape(target_name)}\s*\((?P<params>[^)]*)\)"
    )

    for shader_path in sorted(shader_dir.glob("*.slang")):
        try:
            text = shader_path.read_text()
        except OSError:
            continue

        for line in text.splitlines():
            match = pattern.match(line)
            if match is None:
                continue

            return_type = match.group("return")
            params = match.group("params").strip()
            param_specs: list[str] = []
            input_dims = 0

            if params and params != "void":
                for raw_param in params.split(","):
                    tokens = [token for token in raw_param.strip().split() if token]
                    if not tokens:
                        continue
                    param_name = tokens[-1].rstrip(",")
                    type_tokens = [
                        token
                        for token in tokens[:-1]
                        if token not in _SIGNATURE_QUALIFIERS
                    ]
                    param_type = " ".join(type_tokens) or "float"
                    input_dims += _is_vector_type(param_type)
                    param_specs.append(f"{param_name}: {param_type}")

            return {
                "signature": f"{target_name}({', '.join(param_specs)}) -> {return_type}",
                "input_dims": input_dims,
                "output_dims": _is_vector_type(return_type),
                "param_names": [spec.split(":", 1)[0] for spec in param_specs],
                "param_types": [spec.split(":", 1)[1].strip() for spec in param_specs],
                "source": shader_path.name,
            }

    return {
        "signature": f"{target_name}(...) -> ?",
        "input_dims": None,
        "output_dims": None,
        "param_names": [],
        "param_types": [],
        "source": None,
    }
