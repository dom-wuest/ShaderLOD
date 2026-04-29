"""Parse Slang shader files using SlangPy reflection + text analysis.

Strategy
--------
* **Function enumeration** – regex scan of the source at brace-depth 0 to
  collect candidate names, then validated/enriched via the SlangPy reflection
  API (``module.layout.find_function_by_name``).
* **Global variable discovery** – regex patterns recognise the common
  module-level declarations found in converted Shadertoy shaders.
* **Global usage analysis** – for each global referenced in a function body:
  - detect *reads* (appears in an expression)
  - detect *mutations* (appears as assignment target)
  - for ConstantBuffer globals: identify which struct fields are accessed and
    build :class:`ParamInfo` entries for each float-compatible field so they
    can be added to the MLP input vector.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import slangpy as spy
from slangpy import ModifierID

from .types import (
    IO_IN,
    IO_INOUT,
    IO_OUT,
    FLOAT_TYPES,
    CallGraph,
    FunctionInfo,
    GlobalInfo,
    GlobalUsage,
    ParamInfo,
)

# ---------------------------------------------------------------------------
# Type-name normalisation
# ---------------------------------------------------------------------------

_TYPE_ALIASES: dict[str, str] = {
    "vector<float,2>": "float2",
    "vector<float, 2>": "float2",
    "vector<float,3>": "float3",
    "vector<float, 3>": "float3",
    "vector<float,4>": "float4",
    "vector<float, 4>": "float4",
    "vector<half,2>": "half2",
    "vector<half,3>": "half3",
    "vector<half,4>": "half4",
    "vector<double,2>": "double2",
    "vector<double,3>": "double3",
    "vector<double,4>": "double4",
    "int32_t": "int",
    "uint32_t": "uint",
    "float32_t": "float",
    "float16_t": "half",
    "float64_t": "double",
}


def _canonical_type(type_refl) -> str:
    name = type_refl.full_name
    return _TYPE_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# Comment stripping
# ---------------------------------------------------------------------------


def _strip_comments(src: str) -> str:
    """Return *src* with // and /* */ comments replaced by spaces."""
    result = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group()), src, flags=re.DOTALL)
    result = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), result)
    return result


# ---------------------------------------------------------------------------
# Top-level function name discovery (text-based)
# ---------------------------------------------------------------------------

_NON_FUNC_KEYWORDS = frozenset(
    {
        "struct",
        "class",
        "interface",
        "namespace",
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "return",
        "break",
        "continue",
    }
)


def _extract_candidate_name(segment: str) -> Optional[str]:
    cleaned = re.sub(r"\[.*?\]", "", segment, flags=re.DOTALL)
    m = re.search(r"(\w+)\s*\([^()]*\)", cleaned)
    if not m:
        return None
    name = m.group(1)
    return None if name in _NON_FUNC_KEYWORDS else name


def _find_top_level_function_names(source: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    depth = 0
    pos = 0
    seg_start = 0

    while pos < len(source):
        c = source[pos]
        if c == "{":
            if depth == 0:
                segment = source[seg_start:pos]
                name = _extract_candidate_name(segment)
                if name and name not in seen:
                    names.append(name)
                    seen.add(name)
                seg_start = pos + 1
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                seg_start = pos + 1
        pos += 1

    return names


# ---------------------------------------------------------------------------
# Global variable discovery (text-based)
# ---------------------------------------------------------------------------

_GLOBAL_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"^\s*((?:ConstantBuffer|ParameterBlock)<\w+>)\s+(\w+)\s*;", re.MULTILINE
    ),
    re.compile(r"^\s*(Texture\w+(?:<[\w, ]+>)?)\s+(\w+)\s*;", re.MULTILINE),
    re.compile(r"^\s*(SamplerComparisonState|SamplerState)\s+(\w+)\s*;", re.MULTILINE),
    re.compile(
        r"^\s*((?:RW|Append|Consume)?StructuredBuffer<[\w, ]+>)\s+(\w+)\s*;",
        re.MULTILINE,
    ),
    re.compile(r"^\s*(R?WByteAddressBuffer)\s+(\w+)\s*;", re.MULTILINE),
    re.compile(r"^\s*uniform\s+([\w<>, ]+?)\s+(\w+)\s*;", re.MULTILINE),
    re.compile(
        r"^\s*static\s+(?:const\s+)?(\w[\w<>, ]*?)\s+(\w+)\s*[;=]", re.MULTILINE
    ),
]


def _parse_globals(source: str) -> list[GlobalInfo]:
    stripped = _strip_comments(source)
    seen: set[str] = set()
    result: list[GlobalInfo] = []
    for pat in _GLOBAL_PATTERNS:
        for m in pat.finditer(stripped):
            type_name = m.group(1).strip()
            name = m.group(2).strip()
            if name not in seen:
                result.append(GlobalInfo(name=name, type_name=type_name))
                seen.add(name)
    return result


# ---------------------------------------------------------------------------
# Struct field parsing (for ConstantBuffer element types)
# ---------------------------------------------------------------------------


def _parse_struct_fields(source: str, struct_name: str) -> dict[str, str]:
    """Return ``{field_name: type_name}`` for a struct defined in *source*."""
    pat = re.compile(
        r"\bstruct\s+" + re.escape(struct_name) + r"\s*\{([^}]*)\}", re.DOTALL
    )
    m = pat.search(_strip_comments(source))
    if not m:
        return {}
    body = m.group(1)
    field_pat = re.compile(r"^\s*([\w<>, ]+?)\s+(\w+)\s*;", re.MULTILINE)
    fields: dict[str, str] = {}
    for fm in field_pat.finditer(body):
        type_str = _TYPE_ALIASES.get(fm.group(1).strip(), fm.group(1).strip())
        fname = fm.group(2).strip()
        fields[fname] = type_str
    return fields


# ---------------------------------------------------------------------------
# Function body extraction
# ---------------------------------------------------------------------------


def _extract_function_body(source: str, func_name: str) -> Optional[str]:
    """Return the body text ``{ … }`` of *func_name*, or *None*."""
    pattern = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")

    for match in pattern.finditer(source):
        func_pos = match.start()
        line_start = source.rfind("\n", 0, func_pos) + 1
        if "//" in source[line_start:func_pos]:
            continue

        paren_depth = 0
        pos = match.end() - 1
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

        while pos < len(source) and source[pos] not in ("{", ";"):
            pos += 1
        if pos >= len(source) or source[pos] == ";":
            continue

        brace_start = pos
        depth = 0
        i = brace_start
        while i < len(source):
            if source[i] == "{":
                depth += 1
            elif source[i] == "}":
                depth -= 1
                if depth == 0:
                    return source[brace_start : i + 1]
            i += 1

    return None


# ---------------------------------------------------------------------------
# Global usage analysis
# ---------------------------------------------------------------------------


def _is_assignment_target(body: str, name: str) -> bool:
    """Return True if *name* is written to in *body* (appears as LHS)."""
    # Matches: name =, name.field =, name +=, etc.  but NOT == != <= >=
    pat = re.compile(
        r"\b" + re.escape(name) + r"\b"
        r"(?:\s*(?:\.\w+|\[\w+\]))*"  # optional .field or [index] chains
        r"\s*[+\-*\/&|^%]?=(?!=)"  # assignment operator (not ==)
    )
    return bool(pat.search(body))


def _is_read_in_body(body: str, name: str) -> bool:
    """Return True if *name* is used in any expression context (rvalue).

    Heuristic: strip simple standalone assignment statements ``name = …;``
    and check whether the name still appears.
    """
    # Remove lines that are purely ``name = expr;`` (direct write, not read)
    stripped = re.sub(
        r"\b" + re.escape(name) + r"\b\s*=(?!=)\s*[^;]+;",
        "",
        body,
    )
    return bool(re.search(r"\b" + re.escape(name) + r"\b", stripped))


def _analyze_cb_usage(
    body: str,
    cb_var: str,
    struct_name: str,
    source: str,
) -> tuple[list[str], list[ParamInfo]]:
    """Return *(field_names, float_params)* for a ConstantBuffer variable.

    *field_names* – all struct fields accessed as ``cb_var.fieldname``.
    *float_params* – one :class:`ParamInfo` per float-compatible field,
    with ``name`` set to the access expression ``'cb_var.fieldname'``.
    """
    # Find all accessed fields: pc.iTime, pc.iResolution, …
    field_pat = re.compile(r"\b" + re.escape(cb_var) + r"\.(\w+)\b")
    fields_used = sorted(set(m.group(1) for m in field_pat.finditer(body)))

    # Look up field types from the struct definition
    struct_fields = _parse_struct_fields(source, struct_name)

    float_params: list[ParamInfo] = []
    for fname in fields_used:
        ftype = struct_fields.get(fname)
        if ftype and ftype in FLOAT_TYPES:
            float_params.append(ParamInfo(name=f"{cb_var}.{fname}", type_name=ftype))

    return (fields_used, float_params)


def _analyze_global_usage(
    body: str,
    globals_list: list[GlobalInfo],
    source: str,
) -> list[GlobalUsage]:
    """Return :class:`GlobalUsage` for every global referenced in *body*."""
    result: list[GlobalUsage] = []

    for g in globals_list:
        if not re.search(r"\b" + re.escape(g.name) + r"\b", body):
            continue

        if g.category == "constant_buffer":
            # Extract the element type name: ConstantBuffer<PC> → "PC"
            m = re.match(r"(?:ConstantBuffer|ParameterBlock)<(\w+)>", g.type_name)
            struct_name = m.group(1) if m else ""
            fields, float_params = _analyze_cb_usage(body, g.name, struct_name, source)
            result.append(
                GlobalUsage(
                    info=g,
                    is_read=True,  # CBs are always read-only
                    is_mutated=False,
                    cb_fields=fields,
                    cb_float_params=float_params,
                )
            )
        else:
            is_mut = _is_assignment_target(body, g.name)
            is_rd = _is_read_in_body(body, g.name)
            result.append(GlobalUsage(info=g, is_read=is_rd, is_mutated=is_mut))

    return result


# ---------------------------------------------------------------------------
# Function-call extraction
# ---------------------------------------------------------------------------

_CALL_PATTERN = re.compile(r"\b(\w+)\s*\(")


def _extract_function_calls(body: str, known_names: set[str]) -> set[str]:
    """Return the subset of *known_names* that are called inside *body*."""
    stripped = _strip_comments(body)
    return {
        m.group(1)
        for m in _CALL_PATTERN.finditer(stripped)
        if m.group(1) in known_names
    }


# ---------------------------------------------------------------------------
# ShaderParser
# ---------------------------------------------------------------------------


class ShaderParser:
    """Parse a Slang shader and expose function/global metadata.

    Parameters
    ----------
    device:
        A live ``slangpy.Device`` used to load and compile the module for
        reflection data.
    source_path:
        Path to the ``.slang`` file to parse.
    """

    def __init__(self, device: spy.Device, source_path: Path | str) -> None:
        self._path = Path(source_path)
        self._source = self._path.read_text(encoding="utf-8")
        self._module = device.load_module(str(self._path))
        self._layout = self._module.layout
        self._globals: Optional[list[GlobalInfo]] = None
        self._top_level_names: Optional[set[str]] = None
        self._func_info_cache: dict[str, Optional[FunctionInfo]] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def source_path(self) -> Path:
        return self._path

    def get_globals(self) -> list[GlobalInfo]:
        """Return all module-level global variable declarations."""
        if self._globals is None:
            self._globals = _parse_globals(self._source)
        return self._globals

    def _get_top_level_names(self) -> set[str]:
        """Cached set of all top-level function names (text-scan, no reflection)."""
        if self._top_level_names is None:
            stripped = _strip_comments(self._source)
            self._top_level_names = set(_find_top_level_function_names(stripped))
        return self._top_level_names

    def list_functions(self) -> list[FunctionInfo]:
        """Return :class:`FunctionInfo` for every top-level function found."""
        stripped = _strip_comments(self._source)
        candidates = _find_top_level_function_names(stripped)
        result: list[FunctionInfo] = []
        seen: set[str] = set()
        for name in candidates:
            if name in seen:
                continue
            seen.add(name)
            info = self.get_function_info(name)
            if info is not None:
                result.append(info)
        return result

    def get_function_info(self, func_name: str) -> Optional[FunctionInfo]:
        """Reflect *func_name* and return its :class:`FunctionInfo`, or *None*."""
        if func_name in self._func_info_cache:
            return self._func_info_cache[func_name]

        slang_func = self._layout.find_function_by_name(func_name)
        if slang_func is None:
            self._func_info_cache[func_name] = None
            return None

        func_info = self._build_func_info(slang_func, func_name)

        body = _extract_function_body(self._source, func_name)
        if body:
            func_info.globals_used = _analyze_global_usage(
                body, self.get_globals(), self._source
            )
            known = self._get_top_level_names() - {func_name}
            func_info.direct_callees = sorted(_extract_function_calls(body, known))

        self._func_info_cache[func_name] = func_info
        return func_info

    def analyze_transitive_dependencies(self, func_name: str) -> Optional[CallGraph]:
        """BFS from *func_name* and return a full :class:`CallGraph`.

        Collects every reachable function, all call edges, and merges
        :class:`GlobalUsage` from every node so the caller can see which
        globals the function depends on *transitively*.

        Returns *None* if *func_name* is not found in the shader.
        """
        root = self.get_function_info(func_name)
        if root is None:
            return None

        visited: dict[str, FunctionInfo] = {}
        queue: list[str] = [func_name]

        while queue:
            name = queue.pop(0)
            if name in visited:
                continue
            info = self.get_function_info(name)
            if info is None:
                continue  # not a real shader function (e.g. built-in type constructor)
            visited[name] = info
            for callee in info.direct_callees:
                if callee not in visited:
                    queue.append(callee)

        # Only keep edges where both endpoints resolved to real functions
        edges: list[tuple[str, str]] = [
            (caller, callee)
            for caller, info in visited.items()
            for callee in info.direct_callees
            if callee in visited
        ]

        # Merge GlobalUsage across all nodes (OR flags; union CB fields/params)
        merged: dict[str, GlobalUsage] = {}
        for node_info in visited.values():
            for gu in node_info.globals_used:
                key = gu.info.name
                if key not in merged:
                    merged[key] = GlobalUsage(
                        info=gu.info,
                        is_read=gu.is_read,
                        is_mutated=gu.is_mutated,
                        cb_fields=list(gu.cb_fields),
                        cb_float_params=list(gu.cb_float_params),
                    )
                else:
                    m = merged[key]
                    m.is_read = m.is_read or gu.is_read
                    m.is_mutated = m.is_mutated or gu.is_mutated
                    seen_fields = set(m.cb_fields)
                    for f in gu.cb_fields:
                        if f not in seen_fields:
                            m.cb_fields.append(f)
                            seen_fields.add(f)
                    seen_params = {p.name for p in m.cb_float_params}
                    for p in gu.cb_float_params:
                        if p.name not in seen_params:
                            m.cb_float_params.append(p)
                            seen_params.add(p.name)

        return CallGraph(
            target_name=func_name,
            nodes=list(visited.keys()),
            edges=edges,
            functions=visited,
            all_globals=list(merged.values()),
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _build_func_info(self, slang_func, func_name: str) -> FunctionInfo:
        if slang_func.is_overloaded:
            overloads = [
                self._build_single_func_info(ov, func_name)
                for ov in slang_func.overloads
            ]
            if overloads:
                main = overloads[0]
                main.overloads = overloads[1:]
                return main
            return FunctionInfo(name=func_name)
        return self._build_single_func_info(slang_func, func_name)

    def _build_single_func_info(self, slang_func, func_name: str) -> FunctionInfo:
        params = []
        for p in slang_func.parameters:
            if p.has_modifier(ModifierID.inout):
                io = IO_INOUT
            elif p.has_modifier(ModifierID.out):
                io = IO_OUT
            else:
                io = IO_IN
            params.append(
                ParamInfo(name=p.name, type_name=_canonical_type(p.type), io_type=io)
            )
        ret = "void"
        if slang_func.return_type is not None:
            ret = _canonical_type(slang_func.return_type)
        return FunctionInfo(name=func_name, params=params, return_type=ret)
