"""Data structures describing shader functions and their parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Float type catalogue
# ---------------------------------------------------------------------------

_FLOAT_WIDTHS: dict[str, int] = {
    "float": 1,
    "half": 1,
    "double": 1,
    "float2": 2,
    "half2": 2,
    "double2": 2,
    "float3": 3,
    "half3": 3,
    "double3": 3,
    "float4": 4,
    "half4": 4,
    "double4": 4,
}

FLOAT_TYPES: frozenset[str] = frozenset(_FLOAT_WIDTHS)

_SWIZZLE = ("x", "y", "z", "w")

# IO type strings (mirrors Slang parameter modifiers)
IO_IN = "in"
IO_OUT = "out"
IO_INOUT = "inout"


# ---------------------------------------------------------------------------
# ParamInfo
# ---------------------------------------------------------------------------


@dataclass
class ParamInfo:
    """One function parameter: name, Slang type, and direction."""

    name: str
    type_name: str
    io_type: str = IO_IN  # "in" | "out" | "inout"

    # Direction helpers --------------------------------------------------

    @property
    def is_input(self) -> bool:
        """True for pure-in and inout parameters."""
        return self.io_type in (IO_IN, IO_INOUT)

    @property
    def is_output(self) -> bool:
        """True for pure-out and inout parameters."""
        return self.io_type in (IO_OUT, IO_INOUT)

    # Float compatibility ------------------------------------------------

    @property
    def is_float_compatible(self) -> bool:
        return self.type_name in FLOAT_TYPES

    @property
    def float_count(self) -> int:
        return _FLOAT_WIDTHS.get(self.type_name, 0)

    # Component expansion ------------------------------------------------

    def expand_components(self, name_override: Optional[str] = None) -> list[str]:
        """Component access expressions.

        ``float`` → ``['name']``,  ``float3`` → ``['name.x', 'name.y', 'name.z']``.
        *name_override* substitutes the variable name (e.g. ``'pc.iTime'`` or
        ``'_in_vPos'`` for an inout pre-call snapshot).
        """
        var = name_override if name_override is not None else self.name
        count = self.float_count
        if count == 1:
            return [var]
        return [f"{var}.{_SWIZZLE[i]}" for i in range(count)]

    def __str__(self) -> str:
        prefix = {"out": "out ", "inout": "inout "}.get(self.io_type, "")
        return f"{prefix}{self.type_name} {self.name}"


# ---------------------------------------------------------------------------
# GlobalInfo
# ---------------------------------------------------------------------------


@dataclass
class GlobalInfo:
    """A module-level global variable (uniform, texture, buffer, static …)."""

    name: str
    type_name: str

    @property
    def category(self) -> str:
        """Coarse category used to decide how (or whether) to include in inputs.

        ``constant_buffer``  – ConstantBuffer<T> / ParameterBlock<T>
        ``texture``          – Texture2D, RWTexture2D, …
        ``sampler``          – SamplerState, SamplerComparisonState
        ``buffer``           – StructuredBuffer, ByteAddressBuffer, …
        ``shader_state``     – Static floats / vectors shared between functions
        ``unknown``          – Anything else
        """
        tn = self.type_name
        if tn.startswith(("ConstantBuffer<", "ParameterBlock<")):
            return "constant_buffer"
        if tn.startswith(("Texture", "RWTexture")):
            return "texture"
        if tn in ("SamplerState", "SamplerComparisonState"):
            return "sampler"
        if tn.startswith(
            (
                "RW",
                "StructuredBuffer",
                "ByteAddressBuffer",
                "AppendStructuredBuffer",
                "ConsumeStructuredBuffer",
            )
        ):
            return "buffer"
        if tn in FLOAT_TYPES or tn.startswith(("int", "uint", "bool")):
            return "shader_state"
        return "unknown"

    def __str__(self) -> str:
        return f"{self.type_name} {self.name}"


# ---------------------------------------------------------------------------
# GlobalUsage
# ---------------------------------------------------------------------------


@dataclass
class GlobalUsage:
    """How a function uses one module-level global.

    Attributes
    ----------
    info        – The global's metadata.
    is_read     – The function reads the global's value in an expression.
    is_mutated  – The function writes to the global (side-effect).
    cb_fields   – For ``constant_buffer`` globals: which struct fields the
                  function accesses (e.g. ``["iTime"]`` for ``pc.iTime``).
    cb_float_params – One :class:`ParamInfo` per float-compatible CB field,
                  with ``name`` set to the access expression (``"pc.iTime"``).
                  These become extra MLP inputs.
    """

    info: GlobalInfo
    is_read: bool = False
    is_mutated: bool = False
    cb_fields: list[str] = field(default_factory=list)
    cb_float_params: list[ParamInfo] = field(default_factory=list)

    @property
    def is_non_standard(self) -> bool:
        """True for globals that aren't the standard PC / iChannel / sampler trio."""
        return self.info.category == "shader_state"


# ---------------------------------------------------------------------------
# FunctionInfo
# ---------------------------------------------------------------------------


@dataclass
class FunctionInfo:
    """Reflected information about one shader function."""

    name: str
    params: list[ParamInfo] = field(default_factory=list)
    return_type: str = "void"
    overloads: list[FunctionInfo] = field(default_factory=list)
    globals_used: list[GlobalUsage] = field(default_factory=list)
    direct_callees: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Parameter convenience views
    # ------------------------------------------------------------------ #

    @property
    def input_params(self) -> list[ParamInfo]:
        """Parameters that contribute to MLP inputs (in + inout)."""
        return [p for p in self.params if p.is_input]

    @property
    def output_params(self) -> list[ParamInfo]:
        """Parameters that contribute to MLP outputs (out + inout)."""
        return [p for p in self.params if p.is_output]

    # ------------------------------------------------------------------ #
    # ConstantBuffer / PC extra inputs
    # ------------------------------------------------------------------ #

    @property
    def pc_extra_inputs(self) -> list[ParamInfo]:
        """Float-compatible global inputs appended to the MLP input vector.

        Includes ConstantBuffer float fields and readable shader_state floats
        (static globals).  The latter are included because they represent
        per-frame shader state that influences the function's output.
        """
        result: list[ParamInfo] = []
        for gu in self.globals_used:
            if gu.info.category == "constant_buffer" and gu.is_read:
                result.extend(gu.cb_float_params)
            elif (
                gu.info.category == "shader_state"
                and gu.is_read
                and gu.info.type_name in FLOAT_TYPES
            ):
                result.append(ParamInfo(name=gu.info.name, type_name=gu.info.type_name))
        return result

    # ------------------------------------------------------------------ #
    # Global-state flags
    # ------------------------------------------------------------------ #

    @property
    def has_global_mutations(self) -> bool:
        """True if the function writes to any module-level global."""
        return any(gu.is_mutated for gu in self.globals_used)

    @property
    def mutated_globals(self) -> list[GlobalUsage]:
        return [gu for gu in self.globals_used if gu.is_mutated]

    @property
    def non_standard_globals(self) -> list[GlobalUsage]:
        """Globals that are neither PC uniforms, textures, nor samplers."""
        return [gu for gu in self.globals_used if gu.is_non_standard]

    # ------------------------------------------------------------------ #
    # Float compatibility
    # ------------------------------------------------------------------ #

    @property
    def is_float_only(self) -> bool:
        """True when every parameter (any direction) and the return type are
        float-compatible.  Void return is accepted."""
        if self.return_type not in ("void", *FLOAT_TYPES):
            return False
        return all(p.is_float_compatible for p in self.params)

    # ------------------------------------------------------------------ #
    # Float counts
    # ------------------------------------------------------------------ #

    @property
    def total_input_floats(self) -> int:
        """MLP inputs: in/inout params + ConstantBuffer float fields."""
        return sum(p.float_count for p in self.input_params) + sum(
            p.float_count for p in self.pc_extra_inputs
        )

    @property
    def total_output_floats(self) -> int:
        """MLP outputs: return value + out/inout params."""
        ret = _FLOAT_WIDTHS.get(self.return_type, 0)
        return ret + sum(p.float_count for p in self.output_params)

    @property
    def total_floats(self) -> int:
        return self.total_input_floats + self.total_output_floats

    # ------------------------------------------------------------------ #
    # Component expansion
    # ------------------------------------------------------------------ #

    def expand_inputs(self) -> list[str]:
        """All input component expressions: params (in/inout) + PC fields."""
        result: list[str] = []
        for p in self.input_params:
            result.extend(p.expand_components())
        for p in self.pc_extra_inputs:
            result.extend(p.expand_components())
        return result

    def expand_inputs_presaved(self) -> list[str]:
        """Like :meth:`expand_inputs` but uses ``_in_<name>`` snapshots for
        ``inout`` params (captured before calling the original function).
        PC extra inputs are never presaved – they're always accessed live.
        """
        result: list[str] = []
        for p in self.input_params:
            if p.io_type == IO_INOUT:
                result.extend(p.expand_components(f"_in_{p.name}"))
            else:
                result.extend(p.expand_components())
        for p in self.pc_extra_inputs:
            result.extend(p.expand_components())
        return result

    def expand_outputs(self, return_var: str = "_result") -> list[str]:
        """Output component expressions: return value (if any) + out/inout params."""
        result: list[str] = []
        ret_count = _FLOAT_WIDTHS.get(self.return_type, 0)
        if ret_count == 1:
            result.append(return_var)
        elif ret_count > 1:
            result.extend(f"{return_var}.{_SWIZZLE[i]}" for i in range(ret_count))
        for p in self.output_params:
            result.extend(p.expand_components())
        return result

    # ------------------------------------------------------------------ #
    # Representation
    # ------------------------------------------------------------------ #

    def signature(self) -> str:
        params_str = ", ".join(str(p) for p in self.params)
        return f"{self.return_type} {self.name}({params_str})"

    def __str__(self) -> str:
        return self.signature()


# ---------------------------------------------------------------------------
# CallGraph
# ---------------------------------------------------------------------------


@dataclass
class CallGraph:
    """Transitive call-graph analysis rooted at one shader function.

    Produced by :meth:`ShaderParser.analyze_transitive_dependencies`.
    """

    target_name: str
    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    all_globals: list[GlobalUsage] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Convenience accessors
    # ------------------------------------------------------------------ #

    @property
    def target(self) -> FunctionInfo:
        return self.functions[self.target_name]

    @property
    def has_transitive_mutations(self) -> bool:
        """True if any callee (not the target itself) mutates a global."""
        own_mutated = {gu.info.name for gu in self.target.globals_used if gu.is_mutated}
        return any(
            gu.is_mutated and gu.info.name not in own_mutated for gu in self.all_globals
        )

    @property
    def transitive_mutated_globals(self) -> list[GlobalUsage]:
        """Globals mutated by callees but not by the target directly."""
        own_mutated = {gu.info.name for gu in self.target.globals_used if gu.is_mutated}
        return [
            gu
            for gu in self.all_globals
            if gu.is_mutated and gu.info.name not in own_mutated
        ]

    # ------------------------------------------------------------------ #
    # Target enrichment
    # ------------------------------------------------------------------ #

    def enrich_target(self) -> FunctionInfo:
        """Return target :class:`FunctionInfo` with transitive globals merged in.

        The returned object has the same params/return type as the target but
        ``globals_used`` is extended with every global reached through callees.
        Passing the enriched object to the generator ensures transitive reads
        are included in the MLP input vector.
        """
        target = self.target
        existing = {gu.info.name for gu in target.globals_used}
        extra = [gu for gu in self.all_globals if gu.info.name not in existing]
        return FunctionInfo(
            name=target.name,
            params=target.params,
            return_type=target.return_type,
            overloads=target.overloads,
            globals_used=list(target.globals_used) + extra,
            direct_callees=target.direct_callees,
        )
