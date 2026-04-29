"""ShaderParsing example
======================
Demonstrates the ``shader_parsing`` module:

1. Load a slangtoy shader and list all top-level functions.
2. Inspect a target function in detail (parameters, return type, float
   compatibility, globals used, overloads).
3. If the function is float-only, generate:
   - a data-collection variant (wraps the function to log inputs/outputs)
   - an inference variant (replaces the function with MLP evaluation)

Run from the project root:
    uv run samples/ShaderParsing/example.py
"""

from pathlib import Path

from common.DeviceUtils import create_spy_device
from shader_cfg.ShaderConfig import ShaderConfig
from shader_parsing import ShaderParser, ShaderVariantGenerator, plot_call_graph

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SLANGTOY_ID = "ldlcRf"
TARGET_FUNCTION = "mainImage"
OUTPUT_DIR = Path("samples/ShaderParsing/tmp")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

cfg = ShaderConfig.load(f"slangtoys/{SLANGTOY_ID}/shader.json")
shader_path = cfg.get_slang_path()

print(f"Shader : {shader_path}")
print(f"Target : {TARGET_FUNCTION}")
print()

device = create_spy_device()
parser = ShaderParser(device, shader_path)

# ---------------------------------------------------------------------------
# 1. List all functions
# ---------------------------------------------------------------------------

functions = parser.list_functions()

print(f"Found {len(functions)} top-level function(s):")
for fn in functions:
    ov_note = f"  [{len(fn.overloads)} overload(s)]" if fn.overloads else ""
    float_note = "  [float-only]" if fn.is_float_only else ""
    print(f"  {fn.signature()}{ov_note}{float_note}")

print()

# ---------------------------------------------------------------------------
# 2. Inspect the target function
# ---------------------------------------------------------------------------

target = parser.get_function_info(TARGET_FUNCTION)

if target is None:
    print(f"Function '{TARGET_FUNCTION}' not found in the shader.")
    raise SystemExit(1)

print(f"=== {target.name} ===")
print(f"  Signature  : {target.signature()}")
print(f"  Return type: {target.return_type}")
print("  Parameters :")
for p in target.params:
    compat = "float-compatible" if p.is_float_compatible else "NOT float-compatible"
    print(f"    {p}  ({compat}, {p.float_count} float scalar(s))")

if target.globals_used:
    print("  Globals used:")
    for gu in target.globals_used:
        flags = []
        if gu.is_read:
            flags.append("read")
        if gu.is_mutated:
            flags.append("MUTATED")
        flag_str = ", ".join(flags) if flags else "referenced"
        print(f"    [{gu.info.category}] {gu.info}  ({flag_str})")
        if gu.info.category == "constant_buffer" and gu.cb_fields:
            print(f"      Fields accessed : {', '.join(gu.cb_fields)}")
            if gu.cb_float_params:
                print(
                    f"      Float inputs    : {', '.join(p.name for p in gu.cb_float_params)}"
                )
else:
    print("  Globals used: (none)")

if target.has_global_mutations:
    print("  WARNING: function mutates global variable(s)!")
if target.non_standard_globals:
    names = ", ".join(gu.info.name for gu in target.non_standard_globals)
    print(f"  WARNING: depends on non-standard global(s): {names}")

if target.overloads:
    print(f"  Overloads ({len(target.overloads)}):")
    for ov in target.overloads:
        print(f"    {ov.signature()}")

print()
print(f"  Float-only?         {target.is_float_only}")
print(
    f"  Total input floats : {target.total_input_floats}"
    + (
        f"  ({sum(p.float_count for p in target.input_params)} params"
        f" + {sum(p.float_count for p in target.pc_extra_inputs)} PC fields)"
        if target.pc_extra_inputs
        else ""
    )
)
print(f"  Total output floats: {target.total_output_floats}")
print(f"  Buffer entries/sample: {target.total_floats}")

# ---------------------------------------------------------------------------
# 3. Transitive dependency analysis
# ---------------------------------------------------------------------------

print()
print("Analysing transitive dependencies …")

call_graph = parser.analyze_transitive_dependencies(TARGET_FUNCTION)

if call_graph is None:
    print("  (could not build call graph)")
else:
    callee_names = [n for n in call_graph.nodes if n != TARGET_FUNCTION]
    print(
        f"  Reachable functions  : {len(call_graph.nodes)}  "
        f"({TARGET_FUNCTION} + {len(callee_names)} callee(s))"
    )
    if callee_names:
        print(f"    {', '.join(callee_names)}")

    print(f"  Transitive globals   : {len(call_graph.all_globals)}")
    for gu in call_graph.all_globals:
        origin = (
            "direct"
            if any(gu.info.name == g.info.name for g in target.globals_used)
            else "transitive"
        )
        flags = []
        if gu.is_read:
            flags.append("read")
        if gu.is_mutated:
            flags.append("MUTATED")
        print(
            f"    [{gu.info.category}] {gu.info.name}  ({', '.join(flags)}, {origin})"
        )
        if gu.info.category == "constant_buffer" and gu.cb_fields:
            print(f"      Fields: {', '.join(gu.cb_fields)}")

    if call_graph.has_transitive_mutations:
        mut = ", ".join(gu.info.name for gu in call_graph.transitive_mutated_globals)
        print(f"  WARNING: callees mutate global(s): {mut}")
        print("           The surrogate cannot replicate this side-effect.")

    # Enrich target with transitive globals before generating variants
    enriched = call_graph.enrich_target()
    extra = enriched.total_input_floats - target.total_input_floats
    if extra > 0:
        print(f"  Extra MLP inputs from transitive globals: +{extra} float(s)")
    print(f"  Enriched total input floats : {enriched.total_input_floats}")

    # Save call-graph image
    graph_path = OUTPUT_DIR / f"{SLANGTOY_ID}_call_graph.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_call_graph(call_graph, output_path=graph_path, show=False)

# ---------------------------------------------------------------------------
# 4. Generate shader variants
# ---------------------------------------------------------------------------

if not target.is_float_only:
    print(
        f"\nSkipping variant generation: '{TARGET_FUNCTION}' has non-float "
        "parameter(s) or return type."
    )
    raise SystemExit(0)

print()
print("Generating shader variants …")

gen = ShaderVariantGenerator()
gen_target = enriched if call_graph is not None else target

data_collection_path = OUTPUT_DIR / f"{SLANGTOY_ID}_data_collection.slang"
inference_path = OUTPUT_DIR / f"{SLANGTOY_ID}_inference.slang"

gen.generate_data_collection(shader_path, gen_target, data_collection_path)
print(f"  Data-collection : {data_collection_path}")

gen.generate_inference(shader_path, gen_target, inference_path)
print(f"  Inference       : {inference_path}")

print()
print("Done. Review the generated files in", OUTPUT_DIR)
