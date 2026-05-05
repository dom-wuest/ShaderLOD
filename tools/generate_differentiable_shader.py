"""Generate a differentiable E2E-trainable compute shader from a slangtoy shader.

Usage
-----
    python tools/generate_differentiable_shader.py \\
        --shader   slangtoys/lt2GRD/renderpass_0.slang \\
        --target   calcIrradiance \\
        --entry    mainImage \\
        [--output  slangtoys-diff/lt2GRD/calcIrradiance/differentiable.slang]

The generated shader is written to
    slangtoys-diff/<shader_dir>/<target_func>/differentiable.slang
by default (or to --output if given).  It is written only once; edit it freely
and re-run the training script without regenerating.

What is generated
-----------------
* Every function on the call-path from *entry* to *target* is made
  ``[Differentiable]`` and generic over a ``Model : rtxns::IModule<…>``
  type parameter.  All pure-in parameters are marked ``no_diff``.
  ``inout``/``out`` parameters (which carry gradient) are left unchanged.
* Call-sites of graph functions *not* on the path get a ``no_diff`` prefix
  to prevent the compiler from generating unnecessary derivatives.
* The target function body is replaced by ``model.forward(CoopVec(inputs))``.
* A ``renderImage<Model>`` entry point is appended that calls the generic
  *entry* function.
* ``perPixelLoss`` and ``E2ETrainStep`` entry points are appended for use
  with the e2e_training.py script.

Abort conditions
----------------
The script exits with a non-zero status if any function on the path:
  * Uses a texture or sampler  (cannot differentiate through texture lookups)
  * Mutates a non-PC global   (cannot safely differentiate through side-effects)
"""

import argparse
import sys
from pathlib import Path

from rtxns.NeuralModules import TrainableMLP

from common.DeviceUtils import create_spy_device
from shader_parsing.parser import ShaderParser
from shader_parsing.generator import ShaderVariantGenerator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a differentiable E2E shader variant.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--shader",
        required=True,
        metavar="PATH",
        help="Path to the original renderpass .slang file.",
    )
    p.add_argument(
        "--target",
        required=True,
        metavar="FUNC",
        help="Name of the function to replace with the MLP (e.g. calcIrradiance).",
    )
    p.add_argument(
        "--entry",
        default="mainImage",
        metavar="FUNC",
        help="Rendering entry function to trace from (default: mainImage).",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Output path for the generated shader.  "
            "Defaults to slangtoys-diff/<shader_dir>/<target>/differentiable.slang."
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file even if it already exists.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    shader_path = Path(args.shader).resolve()
    if not shader_path.exists():
        sys.exit(f"ERROR: shader not found: {shader_path}")

    # Default output path: slangtoys-diff/<shader_dir_name>/<target>/differentiable.slang
    if args.output is None:
        shader_dir_name = shader_path.parent.name
        output_path = (
            Path(__file__).parent.parent
            / "slangtoys-diff"
            / shader_dir_name
            / args.target
            / "differentiable.slang"
        )
    else:
        output_path = Path(args.output).resolve()

    if output_path.exists() and not args.force:
        print(f"Output already exists: {output_path}")
        print("Edit it directly or pass --force to regenerate.")
        return

    print(f"Shader : {shader_path}")
    print(f"Target : {args.target}")
    print(f"Entry  : {args.entry}")
    print(f"Output : {output_path}")
    print()

    # Create device for shader reflection.
    device = create_spy_device(
        include_paths=[shader_path.parent],
        enable_debug_layers=False,
    )

    # Parse call graph rooted at the entry function.
    print(f"Parsing call graph from '{args.entry}' …")
    parser = ShaderParser(device, shader_path)
    call_graph = parser.analyze_transitive_dependencies(args.entry)

    if call_graph is None:
        sys.exit(
            f"ERROR: Could not build call graph for '{args.entry}' in {shader_path}.\n"
            "Check that the entry function name is correct."
        )

    # Report what was found.
    print(f"  Functions in graph : {len(call_graph.nodes)}")
    print(f"  Nodes: {', '.join(call_graph.nodes)}")

    if args.target not in call_graph.functions:
        sys.exit(
            f"ERROR: Target function '{args.target}' was not found in the call graph.\n"
            f"Available functions: {', '.join(call_graph.nodes)}"
        )

    target_fi = call_graph.functions[args.target]
    from shader_parsing.types import _FLOAT_WIDTHS

    fan_in = sum(p.float_count for p in target_fi.input_params)
    fan_out = sum(p.float_count for p in target_fi.output_params)
    fan_out += _FLOAT_WIDTHS.get(target_fi.return_type, 0)

    print()
    print(
        f"Target signature : {target_fi.return_type} {args.target}"
        f"({', '.join(str(p) for p in target_fi.params)})"
    )
    print(f"MLP_FAN_IN       : {fan_in}")
    print(f"MLP_FAN_OUT      : {fan_out}")
    print()

    # Generate the differentiable shader.
    print("Generating differentiable shader …")
    generator = ShaderVariantGenerator()
    try:
        result_path = generator.generate_differentiable(
            source_path=shader_path,
            target_func_name=args.target,
            call_graph=call_graph,
            entry_func=args.entry,
            output_path=output_path,
        )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    print(f"Written: {result_path}")
    print()
    print("Next step:")
    print(
        f"  Review/edit {result_path} if needed, then run:\n"
        f"  python samples/AutoDiff/e2e_training.py \\\n"
        f"    --shader   {shader_path} \\\n"
        f"    --diff     {result_path} \\\n"
        f"    --target   {args.target} \\\n"
        f"    --fan-in   {fan_in} \\\n"
        f"    --fan-out  {fan_out}"
    )


if __name__ == "__main__":
    main()
