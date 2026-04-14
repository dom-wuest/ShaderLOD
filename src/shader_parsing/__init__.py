"""shader_parsing – reflect and transform Slang shader files.

Public API
----------
``ShaderParser``        – parse a shader; list functions and globals.
``ShaderVariantGenerator`` – write data-collection / inference variants.
``FunctionInfo``        – data class describing one function.
``ParamInfo``           – data class describing one parameter.
``GlobalInfo``          – data class describing one global variable.
``FLOAT_TYPES``         – frozenset of float-compatible Slang type names.
"""

from .generator import ShaderVariantGenerator
from .parser import ShaderParser
from .types import FLOAT_TYPES, FunctionInfo, GlobalInfo, GlobalUsage, ParamInfo

__all__ = [
    "ShaderParser",
    "ShaderVariantGenerator",
    "FunctionInfo",
    "ParamInfo",
    "GlobalInfo",
    "GlobalUsage",
    "FLOAT_TYPES",
]
