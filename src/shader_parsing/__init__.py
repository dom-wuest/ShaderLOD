"""shader_parsing – reflect and transform Slang shader files.

Public API
----------
``ShaderParser``           – parse a shader; list functions and globals.
``ShaderVariantGenerator`` – write data-collection / inference variants.
``FunctionInfo``           – data class describing one function.
``ParamInfo``              – data class describing one parameter.
``GlobalInfo``             – data class describing one global variable.
``CallGraph``              – transitive call-graph analysis result.
``FLOAT_TYPES``            – frozenset of float-compatible Slang type names.
``plot_call_graph``        – visualise a CallGraph (requires networkx).
"""

from .generator import ShaderVariantGenerator
from .graph import plot_call_graph
from .parser import ShaderParser
from .types import (
    FLOAT_TYPES,
    CallGraph,
    FunctionInfo,
    GlobalInfo,
    GlobalUsage,
    ParamInfo,
)

__all__ = [
    "ShaderParser",
    "ShaderVariantGenerator",
    "FunctionInfo",
    "ParamInfo",
    "GlobalInfo",
    "GlobalUsage",
    "CallGraph",
    "FLOAT_TYPES",
    "plot_call_graph",
]
