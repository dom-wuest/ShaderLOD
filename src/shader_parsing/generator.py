"""Generate data-collection and inference shader variants.

Given a :class:`FunctionInfo` describing a target function and the path to the
original shader, two new ``.slang`` files are written:

Data-collection variant
    The original function is renamed to ``_<name>_orig``.  A wrapper with the
    original name saves any ``inout`` inputs, calls the renamed function, then
    appends all input and output float components to an
    ``AtomicTrainingSampleBuffer``.

Inference variant
    The original function body is replaced by an MLP forward pass.  Inputs are
    packed from ``in``/``inout`` parameters; outputs are written back to the
    return value and to any ``out``/``inout`` parameters.

Supported signatures
--------------------
* Plain return value (float / floatN) with any mix of in / inout / out params.
* ``void`` return with out / inout output parameters.
* All combinations of the above.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .types import (
    IO_IN,
    IO_INOUT,
    IO_OUT,
    FunctionInfo,
    ParamInfo,
    _FLOAT_WIDTHS,
    _SWIZZLE,
)


# ---------------------------------------------------------------------------
# Locating a function definition in source
# ---------------------------------------------------------------------------


def _find_function_extent(source: str, func_name: str) -> Optional[tuple[int, int]]:
    """Return *(start, end)* indices covering the full function definition.

    *start* points to the beginning of the declaration (including any preceding
    attribute annotations such as ``[shader("…")]``).
    *end* is the index just after the closing ``}``.

    Skips forward declarations (``…);``) and call-sites.
    """
    pattern = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")

    for match in pattern.finditer(source):
        func_pos = match.start()

        # Skip occurrences inside line comments
        line_start = source.rfind("\n", 0, func_pos) + 1
        if "//" in source[line_start:func_pos]:
            continue

        # Walk the parameter list to find the closing ')'
        paren_depth = 0
        pos = match.end() - 1  # position of the opening '('
        while pos < len(source):
            c = source[pos]
            if c == "(":
                paren_depth += 1
            elif c == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    pos += 1
                    break
            pos += 1

        # Advance to the next '{' or ';'
        while pos < len(source) and source[pos] not in ("{", ";"):
            pos += 1
        if pos >= len(source) or source[pos] == ";":
            continue  # forward declaration or call-site

        brace_start = pos

        # Walk backwards from the function name to the last '}' or ';'
        # Everything after that boundary is the declaration (incl. attributes).
        back = source[:func_pos]
        last_boundary = -1
        for i in range(len(back) - 1, -1, -1):
            if back[i] in ("}", ";"):
                last_boundary = i
                break
        decl_start = last_boundary + 1

        # Find the matching closing '}'
        depth = 0
        i = brace_start
        while i < len(source):
            if source[i] == "{":
                depth += 1
            elif source[i] == "}":
                depth -= 1
                if depth == 0:
                    return (decl_start, i + 1)
            i += 1

    return None


# ---------------------------------------------------------------------------
# Code-generation helpers
# ---------------------------------------------------------------------------


def _expand_return(return_type: str, var: str) -> list[str]:
    """Component expressions for a return-value variable."""
    count = _FLOAT_WIDTHS.get(return_type, 0)
    if count == 1:
        return [var]
    return [f"{var}.{_SWIZZLE[i]}" for i in range(count)]


def _pack_inputs(func_info: FunctionInfo) -> tuple[str, str]:
    """Return *(declaration_line, input_var_name)* for MLP input packing.

    * Single ``in``/``inout`` parameter with no PC extras → pass directly.
    * Otherwise → pack into ``float[N_in]``.

    Returns ``("", "")`` if there are no inputs.
    """
    n = func_info.total_input_floats
    if n == 0:
        return ("", "")

    # Only shortcut if there's a single param AND no PC extra inputs
    if len(func_info.input_params) == 1 and not func_info.pc_extra_inputs:
        return ("", func_info.input_params[0].name)

    # General case: assemble a flat float vector from all components.
    components = func_info.expand_inputs()
    comp_str = ", ".join(components)
    decl = f"    float _inputs[{n}] = {{ {comp_str} }};"
    return (decl, "_inputs")


def _unpack_outputs(func_info: FunctionInfo, coop_var: str = "_coop_out") -> list[str]:
    """Return a list of lines that distribute the CoopVec result to outputs.

    * The return value (if non-void) is assigned to a new local ``_result``
      (declared here; the caller emits ``return _result;``).
    * ``out``/``inout`` parameters already exist in scope, so they receive a
      plain assignment, not a declaration.
    """
    lines: list[str] = []
    offset = 0

    def _read_chunk(size: int, dest: str, type_name: str, declare: bool) -> str:
        """Emit code to extract ``size`` floats from ``coop_var[offset]``."""
        nonlocal offset
        if size == 1:
            val = f"{coop_var}[{offset}].toFloat()"
            if declare:
                line = f"    {type_name} {dest} = {val};"
            else:
                line = (
                    f"    {dest} = {type_name}({val});"
                    if type_name != "float"
                    else f"    {dest} = {val};"
                )
        else:
            comps = ", ".join(
                f"{coop_var}[{offset + i}].toFloat()" for i in range(size)
            )
            if declare:
                line = f"    {type_name} {dest} = {type_name}({comps});"
            else:
                line = f"    {dest} = {type_name}({comps});"
        offset += size
        return line

    # Return value (if any) – declare a new local '_result'
    ret_count = _FLOAT_WIDTHS.get(func_info.return_type, 0)
    if ret_count > 0:
        lines.append(
            _read_chunk(ret_count, "_result", func_info.return_type, declare=True)
        )

    # out / inout parameters – assign to the existing function parameter
    for p in func_info.output_params:
        lines.append(_read_chunk(p.float_count, p.name, p.type_name, declare=False))

    return lines


# ---------------------------------------------------------------------------
# ShaderVariantGenerator
# ---------------------------------------------------------------------------


class ShaderVariantGenerator:
    """Write data-collection and inference variants of a shader to disk."""

    # ------------------------------------------------------------------ #
    # Data-collection variant
    # ------------------------------------------------------------------ #

    def generate_data_collection(
        self,
        source_path: Path | str,
        func_info: FunctionInfo,
        output_path: Path | str,
    ) -> Path:
        """Write a data-collection shader variant.

        Strategy
        --------
        1. Rename every occurrence of the target function name inside its own
           definition to ``_<name>_orig`` (handles recursive calls too).
        2. Inject a wrapper function with the original name that:

           a. For each ``inout`` parameter: save the pre-call value as
              ``_in_<name>``.
           b. Call the renamed original (capture return value if non-void).
           c. Append *all* inputs (using pre-call saves for ``inout``) followed
              by *all* outputs (return value + ``out``/``inout`` params) to an
              ``AtomicTrainingSampleBuffer<float, N>``.
           d. Return the captured value (skip for void functions).

        3. Add the required buffer globals and the ``AtomicTrainingSampleBuffer``
           import at the top.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        n_total = func_info.total_floats
        orig_name = f"_{func_info.name}_orig"
        param_str = ", ".join(str(p) for p in func_info.params)
        param_names_str = ", ".join(p.name for p in func_info.params)

        # Find and rename the original function definition
        extent = _find_function_extent(source, func_info.name)
        if extent is None:
            raise ValueError(
                f"Could not locate definition of '{func_info.name}' in {source_path}"
            )
        decl_start, decl_end = extent
        original_func_text = source[decl_start:decl_end]
        renamed_func_text = re.sub(
            r"\b" + re.escape(func_info.name) + r"\b",
            orig_name,
            original_func_text,
        )

        # Build wrapper body lines
        body: list[str] = []

        # a) Save inout pre-call values
        for p in func_info.params:
            if p.io_type == IO_INOUT:
                body.append(f"    {p.type_name} _in_{p.name} = {p.name};")

        # b) Call the renamed original
        if func_info.return_type != "void":
            body.append(
                f"    {func_info.return_type} _result = {orig_name}({param_names_str});"
            )
        else:
            body.append(f"    {orig_name}({param_names_str});")

        # c) Append to buffer
        # Inputs: 'in' params and '_in_<name>' snapshots of 'inout' params
        append_components = (
            func_info.expand_inputs_presaved() + func_info.expand_outputs()
        )
        append_str = ", ".join(append_components)
        body.append(
            f"    var _tb = AtomicTrainingSampleBuffer<float, {n_total}>"
            f"(tb_data, tb_counter, tb_maxEntries);"
        )
        body.append(f"    _tb.append({{ {append_str} }});")

        # d) Return (if non-void)
        if func_info.return_type != "void":
            body.append("    return _result;")

        body_str = "\n".join(body)
        wrapper = (
            f"\n// --- data-collection wrapper (auto-generated) ---\n"
            f"{func_info.return_type} {func_info.name}({param_str}) {{\n"
            f"{body_str}\n"
            f"}}\n"
        )

        buffer_globals = (
            "\n// --- training buffer globals (auto-generated) ---\n"
            "RWStructuredBuffer<float> tb_data;\n"
            "RWByteAddressBuffer tb_counter;\n"
            "uniform uint tb_maxEntries;\n"
        )

        result = (
            "import AtomicTrainingSampleBuffer;\n\n"
            + source[:decl_start]
            + "\n\n"
            + renamed_func_text
            + wrapper
            + "\n"
            + source[decl_end:]
            + buffer_globals
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path

    # ------------------------------------------------------------------ #
    # Inference variant
    # ------------------------------------------------------------------ #

    def generate_inference(
        self,
        source_path: Path | str,
        func_info: FunctionInfo,
        output_path: Path | str,
    ) -> Path:
        """Write an inference shader variant.

        Strategy
        --------
        1. Add the RTXNS inference imports and a ``ByteAddressBuffer weights``
           global at the top.
        2. Replace the target function's definition with:

           a. Pack all ``in``/``inout`` parameters into a
              ``float[N_in]``.
           b. Convert to CoopVec with ``CoopVecFromArray``.
           c. Run ``model.forward``.
           d. Unpack the result back:
              - Non-void return → assign to local ``_result`` and ``return``.
              - ``out``/``inout`` params → assign directly.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        param_str = ", ".join(str(p) for p in func_info.params)
        input_decl, input_var = _pack_inputs(func_info)
        output_lines = _unpack_outputs(func_info)

        # Build the replacement function
        lines: list[str] = [
            f"{func_info.return_type} {func_info.name}({param_str}) {{",
            "    MODEL_TYPE model = MODEL_INITIALIZER;",
        ]
        if input_decl:
            lines.append(input_decl)
            lines.append(
                f"    let _coop_in = rtxns::CoopVecFromArray<VECTOR_FORMAT>({input_var});"
            )
        else:
            lines.append(
                f"    let _coop_in = rtxns::CoopVecFromVector<VECTOR_FORMAT>({input_var});"
            )

        lines.append("    let _coop_out = model.forward(_coop_in);")
        lines.extend(output_lines)
        if func_info.return_type != "void":
            lines.append("    return _result;")
        lines.append("}")
        mlp_func = "\n".join(lines) + "\n"

        # Find original function extent
        extent = _find_function_extent(source, func_info.name)
        if extent is None:
            raise ValueError(
                f"Could not locate definition of '{func_info.name}' in {source_path}"
            )
        decl_start, decl_end = extent

        inference_header = (
            "import slangpy;\n"
            "__exported import NeuralModules;\n"
            '#include "model_initializer_autogen.h"\n'
            "\nByteAddressBuffer weights;\n\n"
            "// --- inference variant (auto-generated) ---\n\n"
        )

        result = (
            inference_header
            + source[:decl_start]
            + "\n\n"
            + mlp_func
            + "\n"
            + source[decl_end:]
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path
