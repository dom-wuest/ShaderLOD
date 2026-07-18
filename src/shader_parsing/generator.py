"""Generate data-collection, inference, SlangPy compute, and differentiable shader variants.

Given a :class:`FunctionInfo` describing a target function and the path to the
original shader, new ``.slang`` files are written:

Data-collection variant
    The original function is renamed to ``_<name>_orig``.  A wrapper with the
    original name saves any ``inout`` inputs, calls the renamed function, then
    appends all input and output float components to an
    ``AtomicTrainingSampleBuffer``.

Inference variant
    The original function body is replaced by an MLP forward pass.  Inputs are
    packed from ``in``/``inout`` parameters; outputs are written back to the
    return value and to any ``out``/``inout`` parameters.

SlangPy compute variant
    The graphics-pipeline boilerplate (``ConstantBuffer<PC>``, ``VertexOutput``
    struct, vertex and fragment entry points) is removed and replaced with a
    ``renderImage(float2 uv, …)`` entry point callable via ``spy.Module``.

Differentiable variant
    A compute shader where every function on the call path from the rendering
    entry point to the target function is made ``[Differentiable]`` and generic
    over a ``Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>`` type
    parameter.  The target function body is replaced by ``model.forward(…)``.
    E2E training entry points (``renderImage``, ``perPixelLoss``,
    ``E2ETrainStep``) are appended automatically.

Supported signatures
--------------------
* Plain return value (float / floatN) with any mix of in / inout / out params.
* ``void`` return with out / inout output parameters.
* All combinations of the above.
"""

from __future__ import annotations

import re
import tempfile
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .types import (
    IO_IN,
    IO_INOUT,
    FunctionInfo,
    _FLOAT_WIDTHS,
    _SWIZZLE,
)

if TYPE_CHECKING:
    from .types import CallGraph


# ---------------------------------------------------------------------------
# Locating a function definition in source
# ---------------------------------------------------------------------------


def _remove_struct(source: str, struct_name: str) -> str:
    """Remove ``struct <struct_name> { … };`` from *source*."""
    pattern = re.compile(r"\bstruct\s+" + re.escape(struct_name) + r"\s*\{")
    match = pattern.search(source)
    if not match:
        return source
    start = match.start()
    depth = 0
    i = source.index("{", match.end() - 1)
    while i < len(source):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                if end < len(source) and source[end] == ";":
                    end += 1
                break
        i += 1
    return source[:start] + source[end:]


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
# Differentiable-variant helpers
# ---------------------------------------------------------------------------

_GENERIC_CONSTRAINT = "<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>"


def _unpack_outputs_diff(
    func_info: FunctionInfo, coop_var: str = "_coop_out"
) -> list[str]:
    """Return a list of lines that distribute the CoopVec result to outputs.

    * The return value (if non-void) is assigned to a new local ``_result``
      (declared here; the caller emits ``return _result;``).
    * ``out``/``inout`` parameters already exist in scope, so they receive a
      plain assignment, not a declaration.
    """
    lines: list[str] = []
    offset = 0

    array_var = "_array_out"
    lines.append(
        f"    let {array_var} = rtxns::ArrayFromCoopVec<half, MLP_FAN_OUT>({coop_var});"
    )

    def _read_chunk(size: int, dest: str, type_name: str, declare: bool) -> str:
        """Emit code to extract ``size`` floats from ``coop_var[offset]``."""
        nonlocal offset
        if size == 1:
            val = f"{array_var}[{offset}]"
            if declare:
                line = f"    {type_name} {dest} = {val};"
            else:
                line = (
                    f"    {dest} = {type_name}({val});"
                    if type_name != "float"
                    else f"    {dest} = {val};"
                )
        else:
            comps = ", ".join(f"{array_var}[{offset + i}]" for i in range(size))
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


def _split_params(params_text: str) -> list[str]:
    """Split a parameter list on commas, respecting nested ``<>`` and ``()``."""
    params: list[str] = []
    depth = 0
    current = ""
    for c in params_text:
        if c in "<(":
            depth += 1
            current += c
        elif c in ">)":
            depth -= 1
            current += c
        elif c == "," and depth == 0:
            params.append(current)
            current = ""
        else:
            current += c
    if current.strip():
        params.append(current)
    return params


def _nodiff_in_param(param: str) -> str:
    """Prepend ``no_diff`` to a pure-in param; leave ``inout``/``out``/``no_diff`` alone."""
    s = param.strip()
    if s.startswith(("inout ", "out ", "no_diff ")):
        return s
    return "no_diff " + s


def _find_param_list_bounds(text: str, func_name: str) -> tuple[int, int]:
    """Return *(open_paren, close_paren)* indices for the function's parameter list."""
    m = re.search(r"\b" + re.escape(func_name) + r"\b", text)
    if not m:
        raise ValueError(f"Cannot find '{func_name}' in text")
    # Skip any existing generic parameters <…>
    i = m.end()
    while i < len(text) and text[i] in " \t\n\r":
        i += 1
    if i < len(text) and text[i] == "<":
        depth = 0
        while i < len(text):
            if text[i] == "<":
                depth += 1
            elif text[i] == ">":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
    # Now i should be at '('
    while i < len(text) and text[i] != "(":
        i += 1
    open_p = i
    depth = 0
    while i < len(text):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return open_p, i
        i += 1
    raise ValueError(f"Unmatched '(' for '{func_name}'")


def _insert_last_arg(source: str, func_name: str, new_arg: str) -> str:
    """Add *new_arg* as last argument to every call-site of *func_name* in *source*."""
    pattern = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")
    parts: list[str] = []
    last = 0
    for m in pattern.finditer(source):
        # Skip occurrences inside line comments
        line_start = source.rfind("\n", 0, m.start()) + 1
        if "//" in source[line_start : m.start()]:
            continue
        # Find matching close paren
        depth = 0
        i = m.end() - 1  # at the opening '('
        while i < len(source):
            if source[i] == "(":
                depth += 1
            elif source[i] == ")":
                depth -= 1
                if depth == 0:
                    close = i
                    break
            i += 1
        inner = source[m.end() : close].strip()
        sep = ", " if inner else ""
        parts.append(source[last : m.start()])
        parts.append(source[m.start() : close] + sep + new_arg + ")")
        last = close + 1
    parts.append(source[last:])
    return "".join(parts)


def _prepend_no_diff_to_calls(source: str, func_names: set[str]) -> str:
    """Prepend ``no_diff `` to call-sites of each name in *func_names*."""
    for name in sorted(func_names, key=len, reverse=True):
        pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
        parts: list[str] = []
        last = 0
        for m in pattern.finditer(source):
            line_start = source.rfind("\n", 0, m.start()) + 1
            if "//" in source[line_start : m.start()]:
                parts.append(source[last : m.end()])
                last = m.end()
                continue
            pre = source[: m.start()].rstrip()
            if pre.endswith("no_diff"):
                parts.append(source[last : m.end()])
            else:
                parts.append(source[last : m.start()] + "no_diff " + m.group())
            last = m.end()
        parts.append(source[last:])
        source = "".join(parts)
    return source


def _find_call_path_functions(
    call_graph: "CallGraph", entry_func: str, target_func: str
) -> set[str]:
    """Return names of all functions on any path from *entry_func* to *target_func*."""
    fwd: dict[str, set[str]] = {}
    for caller, callee in call_graph.edges:
        fwd.setdefault(caller, set()).add(callee)

    def _reachable_fwd(start: str) -> set[str]:
        visited: set[str] = set()
        stack = [start]
        while stack:
            n = stack.pop()
            for nb in fwd.get(n, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return visited

    rev: dict[str, set[str]] = {}
    for caller, callee in call_graph.edges:
        rev.setdefault(callee, set()).add(caller)

    def _reachable_rev(start: str) -> set[str]:
        visited: set[str] = set()
        stack = [start]
        while stack:
            n = stack.pop()
            for nb in rev.get(n, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return visited

    fwd_set = _reachable_fwd(entry_func) | {entry_func}
    rev_set = _reachable_rev(target_func) | {target_func}
    return fwd_set & rev_set


def _build_mlp_body(func_info: FunctionInfo) -> str:
    """Return the ``{ … }`` block that replaces the target function with model.forward."""
    input_components: list[str] = []
    for p in func_info.input_params:
        input_components.extend(p.expand_components())

    lines = ["{"]
    n_in = len(input_components)
    if n_in == 0:
        lines.append("    var _coop_in = rtxns::CoopVec<half, MLP_FAN_IN>();")
    elif n_in == 1:
        lines.append(
            f"    var _coop_in = rtxns::CoopVecFromVector<half, MLP_FAN_IN>"
            f"((half)({input_components[0]}));"
        )
    else:
        comp_str = ", ".join(f"{c}" for c in input_components)
        lines.append(f"    float _inputs[MLP_FAN_IN] = {{ {comp_str} }};")
        lines.append(
            "    var _coop_in = rtxns::CoopVecFromArray<half, MLP_FAN_IN>(_inputs);"
        )
    lines.append("    let _coop_out = model.forward(_coop_in);")
    lines.extend(_unpack_outputs_diff(func_info, "_coop_out"))
    if func_info.return_type != "void":
        lines.append("    return _result;")
    lines.append("}")
    return "\n".join(lines)


def _transform_function_text(
    func_text: str,
    func_name: str,
    func_info: FunctionInfo,
    is_target: bool,
    path_funcs: set[str],
    non_path_callees: set[str],
) -> str:
    """Return *func_text* with signature and body rewritten for differentiability."""
    # Locate the function name, then its parameter list
    name_m = re.search(r"\b" + re.escape(func_name) + r"\b", func_text)
    if not name_m:
        raise ValueError(f"Cannot find '{func_name}' in extracted text")

    open_p, close_p = _find_param_list_bounds(func_text, func_name)

    # Locate opening brace of body
    i = close_p + 1
    while i < len(func_text) and func_text[i] != "{":
        i += 1
    brace_p = i

    # Pre-name section: everything before the function name
    pre_name = func_text[: name_m.start()]
    if "[Differentiable]" not in pre_name:
        # Insert [Differentiable] just before the last non-blank line in pre_name
        last_nl = pre_name.rfind("\n")
        pre_name = (
            pre_name[: last_nl + 1] + "[Differentiable]\n" + pre_name[last_nl + 1 :]
        )

    # Transform parameter list
    raw_params = [
        p for p in _split_params(func_text[open_p + 1 : close_p]) if p.strip()
    ]
    new_params = [_nodiff_in_param(p) for p in raw_params] + ["Model model"]
    new_params_text = ", ".join(new_params)

    # Text between ')' and '{' (whitespace / return-type annotation)
    between = func_text[close_p + 1 : brace_p]

    # Body
    body_raw = func_text[brace_p:]  # includes braces
    if is_target:
        new_body = _build_mlp_body(func_info)
    else:
        new_body = body_raw
        for pf in path_funcs - {func_name}:
            new_body = _insert_last_arg(new_body, pf, "model")
        new_body = _prepend_no_diff_to_calls(new_body, non_path_callees)

    return (
        pre_name
        + func_name
        + _GENERIC_CONSTRAINT
        + "("
        + new_params_text
        + ")"
        + between
        + new_body
    )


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

        # c) Acceptance-gated append to buffer.
        # Inputs: 'in' params and '_in_<name>' snapshots of 'inout' params.
        # Seed a per-sample RNG from the input-value bits combined with the frame
        # index and a configurable seed, then append only with probability
        # tb_acceptanceProbability. At 1.0 every sample is accepted (next_1d() is
        # in [0, 1) and therefore always < 1.0), so default behaviour is unchanged.
        input_components = func_info.expand_inputs_presaved()
        append_components = input_components + func_info.expand_outputs()
        append_str = ", ".join(append_components)
        body.append("    uint _seed = tb_seed ^ (uint(pc.iFrame) * 103643u);")
        for comp in input_components:
            body.append(f"    _seed = _seed * 1000000007u ^ asuint({comp});")
        body.append("    var _rng = RNG(_seed);")
        body.append("    if (_rng.next_1d() < tb_acceptanceProbability) {")
        body.append(
            f"        var _tb = AtomicTrainingSampleBuffer<float, {n_total}>"
            f"(tb_data, tb_counter, tb_maxEntries);"
        )
        body.append(f"        _tb.append({{ {append_str} }});")
        body.append("    }")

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
            "uniform float tb_acceptanceProbability;\n"
            "uniform uint tb_seed;\n"
        )

        result = (
            "import AtomicTrainingSampleBuffer;\n"
            "import rng;\n\n"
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
    # SlangPy compute variant
    # ------------------------------------------------------------------ #

    def generate_slangpy_compute(
        self,
        source_path: Path | str,
        output_path: Path | str,
        vertex_entry: str = "vertex_main",
        fragment_entry: str = "fragment_main",
    ) -> Path:
        """Write a SlangPy compute-compatible shader variant.

        Strategy
        --------
        1. Replace ``ConstantBuffer<PC> pc;`` with ``static PC pc;``.
        2. Remove the ``VertexOutput`` struct.
        3. Remove the vertex entry-point function (including its
           ``[shader("vertex")]`` attribute).
        4. Remove the fragment entry-point function (including its
           ``[shader("fragment")]`` attribute).
        5. Append a ``renderImage(float2 uv, …)`` entry point that mirrors
           the convention used in ``lt2GRD_e2e.slang``:
           ``fragCoord = uv * iResolution.xy`` before calling ``mainImage``.

        The resulting shader is callable via ``spy.Module.load_from_file``
        and dispatched per-pixel with a ``(H, W)`` UV buffer.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        # 1. ConstantBuffer<PC> → static PC
        source = re.sub(r"ConstantBuffer<PC>\s+pc\s*;", "static PC pc;", source)

        # 2. Remove VertexOutput struct
        source = _remove_struct(source, "VertexOutput")

        # 3. Remove vertex entry point (attr + function body)
        extent = _find_function_extent(source, vertex_entry)
        if extent:
            source = source[: extent[0]] + source[extent[1] :]

        # 4. Remove fragment entry point (attr + function body)
        extent = _find_function_extent(source, fragment_entry)
        if extent:
            source = source[: extent[0]] + source[extent[1] :]

        # 5. Append renderImage wrapper
        wrapper = (
            "\n// --- slangpy compute entry point (auto-generated) ---\n"
            "float4 renderImage(\n"
            "    float2 uv,\n"
            "    float3 iResolution,\n"
            "    float  iTime,\n"
            "    int    iFrame,\n"
            "    float4 iMouse\n"
            ") {\n"
            "    pc.iResolution = iResolution;\n"
            "    pc.iTime = iTime;\n"
            "    pc.iFrame = iFrame;\n"
            "    pc.iMouse = iMouse;\n"
            "    float4 fragColor;\n"
            "    mainImage(fragColor, uv * iResolution.xy);\n"
            "    return fragColor;\n"
            "}\n"
        )

        result = source + wrapper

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

    # ------------------------------------------------------------------ #
    # Differentiable E2E variant
    # ------------------------------------------------------------------ #

    def generate_differentiable(
        self,
        source_path: Path | str,
        target_func_name: str,
        call_graph: "CallGraph",
        entry_func: str,
        output_path: Path | str,
    ) -> Path:
        """Write a differentiable compute shader for end-to-end MLP training.

        Strategy
        --------
        1. Convert the graphics shader to a compute variant (removes graphics
           boilerplate, adds a ``renderImage`` entry point).
        2. Validate that no function on the path uses textures or mutates
           non-PC globals.
        3. Find every function on any call-path from *entry_func* to
           *target_func_name* in the call graph.
        4. For each such function:

           * Prepend ``[Differentiable]``.
           * Add ``<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>``
             generic constraint.
           * Mark all pure-in parameters ``no_diff``; leave ``inout``/``out``
             parameters unchanged so gradients can flow through them.
           * Append a ``Model model`` parameter.
           * Thread ``model`` through to all path-function call-sites.
           * Prepend ``no_diff`` to call-sites of functions that are in the
             call graph but *not* on the path.

        5. Replace the target function body with a ``model.forward(…)`` call
           that packs inputs into a CoopVec and unpacks outputs.
        6. Replace the auto-generated ``renderImage`` with a generic
           differentiable version that calls the now-generic *entry_func*.
        7. Append ``perPixelLoss`` and ``E2ETrainStep`` entry points.
        8. Prepend the necessary imports and ``#define`` constants.

        Aborts with :class:`ValueError` if:
        * The target is not reachable from the entry function.
        * Any path function uses a texture / sampler.
        * Any path function mutates a non-PC global.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)

        # 1. Generate compute variant into a temp file and read it back.
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".slang")
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            self.generate_slangpy_compute(source_path, tmp_path)
            source = tmp_path.read_text(encoding="utf-8")
        finally:
            tmp_path.unlink(missing_ok=True)

        # 2. Resolve target FunctionInfo from call graph.
        if target_func_name not in call_graph.functions:
            raise ValueError(
                f"Target function '{target_func_name}' was not found in the "
                f"call graph rooted at '{call_graph.target_name}'. "
                "Make sure analyze_transitive_dependencies was called with the "
                "correct entry function."
            )
        target_fi = call_graph.functions[target_func_name]

        # 3. Compute MLP dimensions from explicit parameters only (not PC extras).
        fan_in = sum(p.float_count for p in target_fi.input_params)
        fan_out = sum(p.float_count for p in target_fi.output_params)
        fan_out += _FLOAT_WIDTHS.get(target_fi.return_type, 0)

        if fan_in == 0:
            raise ValueError(
                f"Target function '{target_func_name}' has no float-compatible "
                "input parameters — cannot build an MLP input."
            )
        if fan_out == 0:
            raise ValueError(
                f"Target function '{target_func_name}' has no float-compatible "
                "output — cannot build an MLP output."
            )

        # 4. Find call path.
        path_funcs = _find_call_path_functions(call_graph, entry_func, target_func_name)
        if not path_funcs:
            raise ValueError(
                f"No call path found from '{entry_func}' to '{target_func_name}'. "
                "Verify the entry function name and that the shader was parsed correctly."
            )

        # 5. Validate path functions.
        for func_name in path_funcs:
            fi = call_graph.functions.get(func_name)
            if fi is None:
                continue
            for gu in fi.globals_used:
                cat = gu.info.category
                if cat in ("texture", "sampler"):
                    raise ValueError(
                        f"Function '{func_name}' on the differentiable path uses "
                        f"texture/sampler '{gu.info.name}'. Differentiating through "
                        "texture lookups is not supported — aborting."
                    )
                if gu.is_mutated and cat not in ("constant_buffer",):
                    raise ValueError(
                        f"Function '{func_name}' on the differentiable path mutates "
                        f"global '{gu.info.name}' (category: {cat}). "
                        "Global mutations on the differentiable path are not "
                        "supported — aborting."
                    )

        # 6. Non-path graph functions whose call-sites need no_diff wrapping.
        non_path_callees = set(call_graph.functions.keys()) - path_funcs

        # 7. Collect replacements (start, end, new_text) for each path function.
        replacements: list[tuple[int, int, str]] = []
        for func_name in path_funcs:
            fi = call_graph.functions.get(func_name)
            if fi is None:
                continue
            extent = _find_function_extent(source, func_name)
            if extent is None:
                # May be genuinely absent from the compute source (e.g. a
                # built-in or forward declaration only).
                continue
            decl_start, decl_end = extent
            func_text = source[decl_start:decl_end]
            new_text = _transform_function_text(
                func_text,
                func_name,
                fi,
                is_target=(func_name == target_func_name),
                path_funcs=path_funcs,
                non_path_callees=non_path_callees,
            )
            replacements.append((decl_start, decl_end, new_text))

        # Apply replacements end-to-start so earlier positions stay valid.
        replacements.sort(key=lambda r: r[0], reverse=True)
        for start, end, new_text in replacements:
            source = source[:start] + new_text + source[end:]

        # 8. Remove the auto-generated renderImage wrapper (it now calls the
        #    generic entry_func which requires a Model argument).
        extent = _find_function_extent(source, "renderImage")
        if extent:
            source = source[: extent[0]] + source[extent[1] :]

        # 9. Build header (imports + defines).
        header = (
            "import slangpy;\n"
            "__exported import e2e_boilerplate;\n"
            "\n"
            f"#define MLP_FAN_IN  {fan_in}\n"
            f"#define MLP_FAN_OUT {fan_out}\n"
            "\n"
        )

        # 10. Build new entry points.
        render_wrapper = (
            "\n// --- differentiable compute entry point (auto-generated) ---\n"
            "[Differentiable]\n"
            "float4 renderImage" + _GENERIC_CONSTRAINT + "(\n"
            "    no_diff float2 uv,\n"
            "    no_diff float3 iResolution,\n"
            "    no_diff float  iTime,\n"
            "    no_diff int    iFrame,\n"
            "    no_diff float4 iMouse,\n"
            "    Model model\n"
            ") {\n"
            "    pc.iResolution = iResolution;\n"
            "    pc.iTime = iTime;\n"
            "    pc.iFrame = iFrame;\n"
            "    pc.iMouse = iMouse;\n"
            "    float4 fragColor = float4(0.0f, 0.0f, 0.0f, 1.0f);\n"
            f"    {entry_func}(fragColor, uv * iResolution.xy, model);\n"
            "    return float4(fragColor.xyz, 1.0f);\n"
            "}\n"
        )

        e2e_entrypoints = (
            "\n// --- E2E training entry points (auto-generated) ---\n"
            "\n"
            "[Differentiable]\n"
            "float perPixelLoss" + _GENERIC_CONSTRAINT + "(\n"
            "    no_diff float2 uv,\n"
            "    no_diff float3 resolution,\n"
            "    no_diff float  time,\n"
            "    no_diff int    frame,\n"
            "    no_diff float4 mouse,\n"
            "    Model model,\n"
            "    no_diff float3 refColor\n"
            ") {\n"
            "    float4 rendered = renderImage(uv, resolution, time, frame, mouse, model);\n"
            "    float3 diff = rendered.xyz - refColor;\n"
            "    return dot(diff, diff);\n"
            "}\n"
            "\n"
            "void E2ETrainStep" + _GENERIC_CONSTRAINT + "(\n"
            "    float2 uv,\n"
            "    float3 resolution, float time, int frame, float4 mouse,\n"
            "    Model  model,\n"
            "    float3 refColor,\n"
            "    float  lossScale\n"
            ") {\n"
            "    bwd_diff(perPixelLoss)"
            "(uv, resolution, time, frame, mouse, model, refColor, lossScale);\n"
            "}\n"
        )

        result = header + source + render_wrapper + e2e_entrypoints

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path

    # ------------------------------------------------------------------ #
    # LUT fill variant
    # ------------------------------------------------------------------ #

    def generate_lut_fill(
        self,
        source_path: Path | str,
        func_info: FunctionInfo,
        output_path: Path | str,
    ) -> Path:
        """Write a GPU LUT-fill shader using ``FillableBufferLUT`` + ``Mapping``.

        Strategy
        --------
        Copy the original shader source verbatim (so the target function is
        available) and append a ``void fill_lut_<name>(FillableBufferLUT<...>
        lut, Mapping<IN> mapping, uint thread_id, uint offset)`` wrapper that:

        1. Computes ``idx = thread_id + offset`` and early-exits if out-of-range.
        2. ``lut.to_coord(idx)`` returns the cell-center in ``[0,1]^IN``,
           which is converted to world coords by ``mapping.reverse``.
        3. The world coords are unpacked into the target function's typed
           parameters, the target is called, and outputs are written via
           ``lut.fill(idx, ...)``.

        The resulting shader is meant to be dispatched in batches with
        ``thread_id=grid((batch,))`` and a varying ``offset`` uniform — see
        ``pipeline.lut_stage._dispatch_batched_fill``.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        # Include uniform/global reads (e.g. pc.iTime) as extra grid axes so the
        # LUT dimensionality matches the collected dataset (payload.fan_in).
        n_in = func_info.total_input_floats
        n_out = func_info.total_output_floats

        if n_in == 0:
            raise ValueError(
                f"Target function '{func_info.name}' has no float input parameters."
            )
        if n_out == 0:
            raise ValueError(
                f"Target function '{func_info.name}' has no float outputs."
            )

        # The target reads its uniform axes (e.g. pc.iTime) directly from the
        # constant buffer, which is read-only and unbound during the fill
        # dispatch. Make constant buffers mutable so the fill wrapper can pin
        # each uniform axis to its grid coordinate before calling the target.
        if func_info.pc_extra_inputs:
            source = re.sub(
                r"ConstantBuffer<(\w+)>\s+(\w+)\s*;", r"static \1 \2;", source
            )

        # 1. Declare / read all parameters from the world-space coord array
        param_decls: list[str] = []
        in_offset = 0
        for p in func_info.params:
            if p.is_input:
                count = p.float_count
                if count == 1:
                    param_decls.append(
                        f"    {p.type_name} {p.name} = _world[{in_offset}];"
                    )
                else:
                    comps = ", ".join(f"_world[{in_offset + i}]" for i in range(count))
                    param_decls.append(
                        f"    {p.type_name} {p.name} = {p.type_name}({comps});"
                    )
                in_offset += count
            else:
                param_decls.append(f"    {p.type_name} {p.name};")

        # 1b. Pin each uniform/global axis (e.g. pc.iTime) to its grid coord.
        # These follow the explicit params in expand_inputs / dataset order.
        for p in func_info.pc_extra_inputs:
            for comp in p.expand_components():
                param_decls.append(f"    {comp} = _world[{in_offset}];")
                in_offset += 1

        # 2. Call the target function
        all_names = ", ".join(p.name for p in func_info.params)
        if func_info.return_type != "void":
            call_line = (
                f"    {func_info.return_type} _result = {func_info.name}({all_names});"
            )
        else:
            call_line = f"    {func_info.name}({all_names});"

        # 3. Pack outputs into a flat float[OUT] array for FillableBufferLUT.fill
        out_components = func_info.expand_outputs()
        out_init = ", ".join(out_components)

        fn_name = f"fill_lut_{func_info.name}"
        fill_fn = (
            "\n// --- LUT fill wrapper (auto-generated) ---\n"
            "__exported import ilut;\n"
            "__exported import fillable_buffer_lut;\n"
            "\n"
            f"void {fn_name}(\n"
            f"    FillableBufferLUT<float, {n_out}, {n_in}> lut,\n"
            f"    Mapping<{n_in}> mapping,\n"
            "    uint thread_id,\n"
            "    uint offset\n"
            ") {\n"
            "    uint idx = thread_id + offset;\n"
            "    if (idx >= uint(lut.n_cells)) return;\n"
            "    let _norm = lut.to_coord(idx);\n"
            "    let _world = mapping.reverse(_norm);\n"
            + "\n".join(param_decls)
            + "\n"
            + call_line
            + "\n"
            f"    float _out[{n_out}] = {{ {out_init} }};\n"
            "    lut.fill(idx, _out);\n"
            "}\n"
        )

        result = source + fill_fn
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path

    # ------------------------------------------------------------------ #
    # LUT inference variant
    # ------------------------------------------------------------------ #

    def generate_lut_inference(
        self,
        source_path: Path | str,
        func_info: FunctionInfo,
        output_path: Path | str,
        sampling: str = "linear",
    ) -> Path:
        """Write a LUT-inference shader for the buffer-backed LUT family.

        The original target function body is replaced by a lookup against a
        ``BufferLUT`` (nearest) or ``LerpBufferLUT`` (multilinear), both backed
        by shader globals that ``BufferLUTAttachment`` populates at runtime.

        ``sampling`` selects the concrete struct:
            "nn"     -> BufferLUT
            "linear" -> LerpBufferLUT
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        # Include uniform/global reads (e.g. pc.iTime) as extra lookup axes so
        # the lookup coordinate matches the LUT built by generate_lut_fill.
        n_in = func_info.total_input_floats
        n_out = func_info.total_output_floats
        if n_in == 0:
            raise ValueError(
                f"Target function '{func_info.name}' has no float input parameters."
            )
        if n_out == 0:
            raise ValueError(
                f"Target function '{func_info.name}' has no float outputs."
            )

        if sampling == "nn":
            lut_struct = f"BufferLUT<float, {n_out}, {n_in}>"
        elif sampling == "linear":
            lut_struct = f"LerpBufferLUT<float, {n_out}, {n_in}>"
        else:
            raise ValueError(
                f"Unknown LUT sampling '{sampling}'. Use 'nn' or 'linear'."
            )

        # params (in/inout) followed by uniform axes (e.g. pc.iTime), read live.
        input_comps = func_info.expand_inputs()
        comp_str = ", ".join(input_comps)

        body_lines: list[str] = ["{"]
        body_lines.append(f"    float _world[{n_in}] = {{ {comp_str} }};")
        body_lines.append(
            f"    Mapping<{n_in}> _map = Mapping<{n_in}>("
            "g_map_scale, g_map_offset, g_map_clamp);"
        )
        body_lines.append("    let _norm = _map.map(_world);")
        body_lines.append(
            f"    {lut_struct} _lut = {lut_struct}("
            "g_lut_data, g_lut_resolutions, g_lut_strides, g_lut_n_cells);"
        )
        body_lines.append("    let _out = _lut.lookup(_norm);")

        offset = 0
        ret_count = _FLOAT_WIDTHS.get(func_info.return_type, 0)
        if ret_count == 1:
            body_lines.append(f"    {func_info.return_type} _result = _out[{offset}];")
            offset += 1
        elif ret_count > 1:
            comps = ", ".join(f"_out[{offset + i}]" for i in range(ret_count))
            body_lines.append(
                f"    {func_info.return_type} _result = "
                f"{func_info.return_type}({comps});"
            )
            offset += ret_count

        for p in func_info.output_params:
            count = p.float_count
            if count == 1:
                body_lines.append(f"    {p.name} = _out[{offset}];")
            else:
                comps = ", ".join(f"_out[{offset + i}]" for i in range(count))
                body_lines.append(f"    {p.name} = {p.type_name}({comps});")
            offset += count

        if func_info.return_type != "void":
            body_lines.append("    return _result;")
        body_lines.append("}")
        new_body = "\n".join(body_lines)

        param_str = ", ".join(str(p) for p in func_info.params)
        new_func = (
            f"{func_info.return_type} {func_info.name}({param_str})\n" + new_body + "\n"
        )

        extent = _find_function_extent(source, func_info.name)
        if extent is None:
            raise ValueError(
                f"Could not locate definition of '{func_info.name}' in {source_path}"
            )
        decl_start, decl_end = extent

        lut_header = (
            "import slangpy;\n"
            "__exported import ilut;\n"
            "__exported import buffer_lut;\n"
            "\n"
            "// --- LUT inference globals (bound by BufferLUTAttachment) ---\n"
            "StructuredBuffer<float> g_lut_data;\n"
            f"int g_lut_resolutions[{n_in}];\n"
            f"int g_lut_strides[{n_in}];\n"
            "int g_lut_n_cells;\n"
            f"float g_map_scale[{n_in}];\n"
            f"float g_map_offset[{n_in}];\n"
            "int g_map_clamp;\n"
            "\n"
            "// --- LUT inference variant (auto-generated) ---\n\n"
        )

        result = (
            lut_header
            + source[:decl_start]
            + "\n\n"
            + new_func
            + "\n"
            + source[decl_end:]
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path

    # ------------------------------------------------------------------ #
    # PySR inference variant
    # ------------------------------------------------------------------ #

    def generate_pysr_inference(
        self,
        source_path: Path | str,
        func_info: FunctionInfo,
        output_path: Path | str,
        *,
        output_expressions: list[str],
    ) -> Path:
        """Write an inference shader whose target body is a PySR expression.

        The target function's body is replaced by a straight-line evaluation of
        ``output_expressions`` — one Slang scalar expression per output float, in
        :meth:`FunctionInfo.expand_outputs` order. The expressions reference the
        flattened inputs as ``x0, x1, …`` (PySR's feature names), so we first
        declare ``float x{i} = <component>;`` for every input component in
        :meth:`FunctionInfo.expand_inputs` order — the same order the dataset was
        collected in. Outputs are unpacked to the return value / out-params via
        the same offset walk as :meth:`generate_lut_inference`.

        Unlike the MLP/LUT variants this needs no extra imports or globals: the
        expression is pure arithmetic inlined into the original shader source.
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        source = source_path.read_text(encoding="utf-8")

        input_comps = func_info.expand_inputs()
        n_in = len(input_comps)
        n_out = func_info.total_output_floats
        if n_in == 0:
            raise ValueError(
                f"Target function '{func_info.name}' has no float input components."
            )
        if len(output_expressions) != n_out:
            raise ValueError(
                f"generate_pysr_inference expected {n_out} output expression(s) "
                f"(total_output_floats) but got {len(output_expressions)}."
            )

        body_lines: list[str] = ["{"]
        for i, comp in enumerate(input_comps):
            body_lines.append(f"    float x{i} = {comp};")
        out_init = ", ".join(output_expressions)
        body_lines.append(f"    float _out[{n_out}] = {{ {out_init} }};")

        # Unpack _out -> return value (if any) + out/inout params.
        offset = 0
        ret_count = _FLOAT_WIDTHS.get(func_info.return_type, 0)
        if ret_count == 1:
            body_lines.append(f"    {func_info.return_type} _result = _out[{offset}];")
            offset += 1
        elif ret_count > 1:
            comps = ", ".join(f"_out[{offset + i}]" for i in range(ret_count))
            body_lines.append(
                f"    {func_info.return_type} _result = "
                f"{func_info.return_type}({comps});"
            )
            offset += ret_count

        for p in func_info.output_params:
            count = p.float_count
            if count == 1:
                body_lines.append(f"    {p.name} = _out[{offset}];")
            else:
                comps = ", ".join(f"_out[{offset + i}]" for i in range(count))
                body_lines.append(f"    {p.name} = {p.type_name}({comps});")
            offset += count

        if func_info.return_type != "void":
            body_lines.append("    return _result;")
        body_lines.append("}")
        new_body = "\n".join(body_lines)

        param_str = ", ".join(str(p) for p in func_info.params)
        new_func = (
            f"{func_info.return_type} {func_info.name}({param_str})\n" + new_body + "\n"
        )

        extent = _find_function_extent(source, func_info.name)
        if extent is None:
            raise ValueError(
                f"Could not locate definition of '{func_info.name}' in {source_path}"
            )
        decl_start, decl_end = extent

        header = "// --- PySR inference variant (auto-generated) ---\n\n"
        result = (
            header + source[:decl_start] + "\n\n" + new_func + "\n" + source[decl_end:]
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result, encoding="utf-8")
        return output_path
