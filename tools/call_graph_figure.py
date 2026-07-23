"""Export a shader's call graph with the surrogate's pruning scope marked.

Motivation
----------
Replacing a shader function with a learned surrogate does two things that are
easiest to explain with a picture:

1. It **prunes the target's entire call subtree** – every function that is only
   reachable through the target disappears from the inference shader.
2. It makes the surrogate's **input dimension larger than the target's
   signature**: inputs are the ``in``/``inout`` parameters *plus* every uniform
   and global read by the target *plus* every uniform and global read by the
   pruned sub-functions (the ``transitive_globals`` path in
   ``pipeline.run_pipeline``).  Outputs are the return value plus ``out``/
   ``inout`` parameters.

This tool renders the shader's call graph rooted at ``mainImage``, attaches the
uniform / global variables as their own nodes, and flags which functions belong
to the pruned subtree.

Two pruning flags are emitted per function, because they differ:

``in_target_subtree``
    Reachable from the target – i.e. part of what the surrogate learns.
``exclusive``
    Reachable *only* through the target – i.e. what actually disappears from the
    shader.  A helper such as ``Noise`` that is also called from outside the
    subtree is ``in_target_subtree`` but not ``exclusive``.

Two forms are exported (``--mode``):

``graph``
    One node per function; a callee shared by two branches is one node.  Compact,
    but the pruning scope needs the two flags above to be read correctly.
``tree``
    The DAG expanded so every distinct call path is its own node.  ``Noise``
    appears twice – once under ``Waves`` (pruned) and once under ``WavesDetail``
    (surviving) – so "everything below the target is pruned" is literally true of
    the picture.  Uniforms/globals become leaves of each instance.

Outputs (``output/call_graph/<shader-id>-<target>/`` by default):

    graph.json / tree.json   nodes, edges, flags + the dimension breakdown
    graph.dot  / tree.dot    plain Graphviz (rankdir=LR), no styling
    graph.pdf  / tree.pdf    quick visual sanity check – minimal styling

Usage:
    uv run tools/call_graph_figure.py <shader-id> <target-function>

Examples:
    uv run tools/call_graph_figure.py XdsGDB TraceOcean
    uv run tools/call_graph_figure.py XdsGDB TraceOcean --mode tree
    uv run tools/call_graph_figure.py XdsGDB TraceOcean --root fragment_main
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import slangpy as spy

from pipeline.runtime import build_device, close_device
from pipeline.shader_check import validate_shader_assets
from shader_parsing.parser import ShaderParser
from shader_parsing.types import CallGraph, FunctionInfo

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "output" / "call_graph"

_DEFAULT_ROOT = "mainImage"


# ---------------------------------------------------------------------------
# Graph traversal helpers
# ---------------------------------------------------------------------------


def _adjacency(edges: list[tuple[str, str]]) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for caller, callee in edges:
        adj.setdefault(caller, set()).add(callee)
    return adj


def _bfs_depths(adj: dict[str, set[str]], root: str) -> dict[str, int]:
    """BFS distance from *root*; unreachable nodes are simply absent."""
    depths = {root: 0}
    queue = [root]
    while queue:
        node = queue.pop(0)
        for succ in sorted(adj.get(node, ())):
            if succ not in depths:
                depths[succ] = depths[node] + 1
                queue.append(succ)
    return depths


def _reachable_without(adj: dict[str, set[str]], root: str, excluded: str) -> set[str]:
    """Nodes reachable from *root* when *excluded* is deleted from the graph."""
    if root == excluded:
        return set()
    seen = {root}
    stack = [root]
    while stack:
        node = stack.pop()
        for succ in adj.get(node, ()):
            if succ == excluded or succ in seen:
                continue
            seen.add(succ)
            stack.append(succ)
    return seen


# ---------------------------------------------------------------------------
# Node construction
# ---------------------------------------------------------------------------


def _param_entry(p) -> dict[str, Any]:
    return {
        "name": p.name,
        "type": p.type_name,
        "io": p.io_type,
        "float_count": p.float_count,
    }


def _function_nodes(
    full: CallGraph,
    subtree: CallGraph,
    *,
    root: str,
    target: str,
) -> list[dict[str, Any]]:
    adj = _adjacency(full.edges)
    depths = _bfs_depths(adj, root)
    survivors = _reachable_without(adj, root, target)
    in_subtree = set(subtree.nodes)

    nodes: list[dict[str, Any]] = []
    for name in full.nodes:
        info = full.functions[name]
        nodes.append(
            {
                "id": name,
                "kind": "function",
                "name": name,
                "signature": info.signature(),
                "return_type": info.return_type,
                "params": [_param_entry(p) for p in info.params],
                "depth": depths.get(name),
                "is_root": name == root,
                "is_target": name == target,
                "in_target_subtree": name in in_subtree,
                "exclusive": name in in_subtree and name not in survivors,
                "is_float_only": info.is_float_only,
                "direct_callees": [
                    c for c in info.direct_callees if c in full.functions
                ],
                "overload_count": len(info.overloads),
            }
        )
    return nodes


def _global_id(cb_var: str, field: str) -> str:
    return f"{cb_var}.{field}"


def _global_nodes_and_edges(
    full: CallGraph,
    enriched: FunctionInfo,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build global nodes (CB fields split out) and the read/mutate edges.

    ConstantBuffer globals become one node per *accessed field* (``pc.iTime``)
    because that is the granularity at which they enter the surrogate's input
    vector.  Textures, samplers, buffers and static globals stay one node each.
    """
    in_vector = {p.name for p in enriched.pc_extra_inputs}

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for func_name in full.nodes:
        info = full.functions[func_name]
        for gu in info.globals_used:
            g = gu.info
            if g.category == "constant_buffer":
                # Field types come from the merged usage where available.
                field_types = {
                    p.name: p.type_name for p in full_cb_params(full, g.name)
                }
                for field in gu.cb_fields:
                    gid = _global_id(g.name, field)
                    if gid not in nodes:
                        nodes[gid] = {
                            "id": gid,
                            "kind": "global",
                            "name": gid,
                            "category": g.category,
                            "type": field_types.get(gid),
                            "parent": g.name,
                            "contributes_to_input_vector": gid in in_vector,
                        }
                    edges.append({"type": "read", "from": func_name, "to": gid})
            else:
                gid = g.name
                if gid not in nodes:
                    nodes[gid] = {
                        "id": gid,
                        "kind": "global",
                        "name": gid,
                        "category": g.category,
                        "type": g.type_name,
                        "parent": None,
                        "contributes_to_input_vector": gid in in_vector,
                    }
                if gu.is_read:
                    edges.append({"type": "read", "from": func_name, "to": gid})
                if gu.is_mutated:
                    edges.append({"type": "mutate", "from": func_name, "to": gid})

    return list(nodes.values()), edges


def full_cb_params(full: CallGraph, cb_name: str) -> list:
    """All ``ParamInfo`` entries known for ConstantBuffer *cb_name*.

    ``CallGraph.all_globals`` merges the per-function usages, so this is the
    most complete field-type table available without re-parsing the struct.
    """
    for gu in full.all_globals:
        if gu.info.name == cb_name:
            return gu.cb_float_params
    return []


def _call_edges(full: CallGraph, subtree: CallGraph) -> list[dict[str, Any]]:
    in_subtree = set(subtree.nodes)
    seen: set[tuple[str, str]] = set()
    edges: list[dict[str, Any]] = []
    for caller, callee in full.edges:
        if (caller, callee) in seen:
            continue
        seen.add((caller, callee))
        edges.append(
            {
                "type": "call",
                "from": caller,
                "to": callee,
                "in_pruned_subtree": caller in in_subtree and callee in in_subtree,
            }
        )
    return edges


# ---------------------------------------------------------------------------
# Dimension breakdown
# ---------------------------------------------------------------------------


def _dims_block(subtree: CallGraph, enriched: FunctionInfo) -> dict[str, Any]:
    """The input/output dimension arithmetic, read off the enriched target."""
    own = subtree.target  # un-enriched: only globals the target body touches
    own_globals = {p.name for p in own.pc_extra_inputs}

    return {
        "target": enriched.name,
        "input_floats": enriched.total_input_floats,
        "output_floats": enriched.total_output_floats,
        "inputs": enriched.expand_inputs(),
        "outputs": enriched.expand_outputs(),
        "input_breakdown": {
            "params": [_param_entry(p) for p in enriched.input_params],
            "globals": [
                {
                    "name": p.name,
                    "type": p.type_name,
                    "float_count": p.float_count,
                    "from_pruned_callee": p.name not in own_globals,
                }
                for p in enriched.pc_extra_inputs
            ],
        },
        "output_breakdown": {
            "return_type": enriched.return_type,
            "params": [_param_entry(p) for p in enriched.output_params],
        },
        "globals_from_pruned_callees": [
            p.name for p in enriched.pc_extra_inputs if p.name not in own_globals
        ],
    }


# ---------------------------------------------------------------------------
# Call tree (the DAG expanded so every distinct call path is its own node)
# ---------------------------------------------------------------------------


def _tree_nodes_and_edges(
    full: CallGraph,
    *,
    root: str,
    target: str,
    func_flags: dict[str, dict[str, Any]],
    global_types: dict[str, dict[str, Any]],
    include_globals: bool,
    max_depth: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand the call DAG into a tree by duplicating shared callees.

    A function reached through two different call paths becomes two nodes, which
    is what makes the pruning scope unambiguous: the ``Noise`` instance under the
    target is pruned, while the one reached via a sibling branch survives.

    Node ids are the call path joined with ``/`` (``mainImage/TraceOcean/…``);
    ``function`` carries the underlying name.  Recursion is not expanded: a
    function that appears in its own ancestor path is emitted once and flagged
    ``recursive``.
    """
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def _visit(name: str, path: list[str], under_target: bool) -> str:
        node_path = path + [name]
        nid = "/".join(node_path)
        depth = len(path)
        flags = func_flags.get(name, {})
        recursive = name in path
        truncated = depth >= max_depth

        nodes.append(
            {
                "id": nid,
                "kind": "function",
                "name": name,
                "function": name,
                "path": node_path,
                "depth": depth,
                "signature": flags.get("signature"),
                "return_type": flags.get("return_type"),
                "params": flags.get("params", []),
                "is_root": depth == 0,
                "is_target": name == target,
                # Instance-level: this occurrence sits inside the pruned subtree.
                "under_target": under_target or name == target,
                # Function-level (from the DAG): the definition disappears entirely.
                "in_target_subtree": flags.get("in_target_subtree", False),
                "exclusive": flags.get("exclusive", False),
                "is_float_only": flags.get("is_float_only"),
                "recursive": recursive,
                "truncated": truncated and not recursive,
            }
        )

        child_under = under_target or name == target
        info = full.functions.get(name)

        if include_globals and info is not None:
            for gu in info.globals_used:
                g = gu.info
                if g.category == "constant_buffer":
                    for field in gu.cb_fields:
                        gid = _global_id(g.name, field)
                        _add_global_leaf(gid, nid, node_path, depth, "read")
                else:
                    if gu.is_read:
                        _add_global_leaf(g.name, nid, node_path, depth, "read")
                    if gu.is_mutated:
                        _add_global_leaf(g.name, nid, node_path, depth, "mutate")

        if info is not None and not recursive and not truncated:
            for callee in info.direct_callees:
                if callee not in full.functions:
                    continue
                child_id = _visit(callee, node_path, child_under)
                edges.append(
                    {
                        "type": "call",
                        "from": nid,
                        "to": child_id,
                        "in_pruned_subtree": child_under,
                    }
                )
        return nid

    def _add_global_leaf(
        gid: str, parent_id: str, parent_path: list[str], depth: int, etype: str
    ) -> None:
        leaf_id = f"{parent_id}/{gid}"
        meta = global_types.get(gid, {})
        if not any(n["id"] == leaf_id for n in nodes):
            nodes.append(
                {
                    "id": leaf_id,
                    "kind": "global",
                    "name": gid,
                    "global": gid,
                    "path": parent_path + [gid],
                    "depth": depth + 1,
                    "category": meta.get("category"),
                    "type": meta.get("type"),
                    "parent": meta.get("parent"),
                    "contributes_to_input_vector": meta.get(
                        "contributes_to_input_vector", False
                    ),
                }
            )
        edges.append({"type": etype, "from": parent_id, "to": leaf_id})

    _visit(root, [], False)
    return nodes, edges


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def _dot_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _dot_attrs(d: dict[str, Any], keys: list[str]) -> str:
    parts = [f'{k}="{_dot_value(d[k])}"' for k in keys if d.get(k) is not None]
    return ", ".join(parts)


def write_dot(graph: dict[str, Any], path: Path) -> None:
    """Plain Graphviz export – flags as attributes, no colours or fonts."""
    lines = [f"digraph call_{graph['form']} {{", "  rankdir=LR;"]

    node_keys = [
        "kind",
        "depth",
        "is_root",
        "is_target",
        "in_target_subtree",
        "exclusive",
        "is_float_only",
        "category",
        "parent",
        "contributes_to_input_vector",
        # tree-only
        "function",
        "under_target",
        "recursive",
        "truncated",
    ]
    for n in graph["nodes"]:
        attrs = _dot_attrs(n, node_keys)
        lines.append(f'  "{n["id"]}" [label="{n["name"]}", {attrs}];')

    for e in graph["edges"]:
        attrs = _dot_attrs(e, ["in_pruned_subtree"])
        sep = ", " if attrs else ""
        lines.append(
            f'  "{e["from"]}" -> "{e["to"]}" [etype="{e["type"]}"{sep}{attrs}];'
        )

    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pdf(graph: dict[str, Any], path: Path, *, root: str) -> None:
    """Minimal left-to-right node-link rendering for eyeballing the export."""
    import matplotlib.pyplot as plt
    import networkx as nx

    func_nodes = [n for n in graph["nodes"] if n["kind"] == "function"]
    global_nodes = [n for n in graph["nodes"] if n["kind"] == "global"]

    G = nx.DiGraph()
    for n in graph["nodes"]:
        G.add_node(n["id"])
    for e in graph["edges"]:
        G.add_edge(e["from"], e["to"])

    is_tree = graph["form"] == "tree"
    if is_tree:
        pos = _tree_layout(graph)
        # One row per leaf; ~0.6in each so the circles don't collide.
        rows = len([n for n in graph["nodes"] if not _has_children(graph, n["id"])])
        height = max(6.0, 0.6 * max(rows, 1))
    else:
        pos = _layered_layout(func_nodes, global_nodes)
        rows = max(len(func_nodes), len(global_nodes))
        height = max(6.0, 0.45 * max(rows, 1))
    fig, ax = plt.subplots(figsize=(16, height))
    ax.set_axis_off()

    def _face(n: dict[str, Any]) -> str:
        if n["kind"] == "global":
            return "#DDDDDD"
        if n["is_target"]:
            return "#FFD700"
        if is_tree:
            # In a tree the instance decides: an occurrence under the target is
            # pruned even if the function itself survives on another branch.
            if n["under_target"]:
                return "#F5B7B1" if n["exclusive"] else "#FADBD8"
            return "#FFFFFF"
        if n["exclusive"]:
            return "#F5B7B1"
        if n["in_target_subtree"]:
            return "#FADBD8"
        return "#FFFFFF"

    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=[n["id"] for n in func_nodes],
        node_color=[_face(n) for n in func_nodes],
        node_size=1600,
        edgecolors="black",
        linewidths=[2.5 if n["is_target"] else 0.8 for n in func_nodes],
        ax=ax,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=[n["id"] for n in global_nodes],
        node_color=[_face(n) for n in global_nodes],
        node_shape="s",
        node_size=1200,
        edgecolors="black",
        linewidths=0.8,
        ax=ax,
    )
    nx.draw_networkx_labels(
        G, pos, labels={n["id"]: n["name"] for n in graph["nodes"]}, font_size=6, ax=ax
    )

    call = [(e["from"], e["to"]) for e in graph["edges"] if e["type"] == "call"]
    access = [(e["from"], e["to"]) for e in graph["edges"] if e["type"] != "call"]
    nx.draw_networkx_edges(
        G, pos, edgelist=call, edge_color="#444444", width=1.2, arrowsize=10, ax=ax
    )
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=access,
        edge_color="#999999",
        style="dashed",
        width=0.7,
        arrowsize=8,
        ax=ax,
    )

    dims = graph["dims"]
    ax.set_title(
        f"{graph['shader_id']}: call {graph['form']} from '{root}', "
        f"target '{graph['target']}' "
        f"({dims['input_floats']} in / {dims['output_floats']} out floats)",
        fontsize=10,
    )
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _has_children(graph: dict[str, Any], nid: str) -> bool:
    return any(e["from"] == nid for e in graph["edges"])


def _tree_layout(graph: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Tidy left-to-right tree: leaves stack downward, parents centre on kids."""
    children: dict[str, list[str]] = {}
    for e in graph["edges"]:
        children.setdefault(e["from"], []).append(e["to"])
    by_id = {n["id"]: n for n in graph["nodes"]}
    root_id = next(n["id"] for n in graph["nodes"] if n.get("is_root"))

    pos: dict[str, tuple[float, float]] = {}
    counter = [0.0]

    def _place(nid: str) -> float:
        depth = by_id[nid]["depth"]
        kids = children.get(nid, [])
        if not kids:
            y = counter[0]
            counter[0] -= 1.0
        else:
            ys = [_place(k) for k in kids]
            y = sum(ys) / len(ys)
        pos[nid] = (float(depth) * 3.2, y)
        return y

    _place(root_id)
    return pos


def _layered_layout(
    func_nodes: list[dict[str, Any]],
    global_nodes: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    """x = BFS depth (left to right), y = index within the depth column."""
    by_depth: dict[int, list[str]] = {}
    max_depth = 0
    for n in func_nodes:
        d = n["depth"] if n["depth"] is not None else 0
        by_depth.setdefault(d, []).append(n["id"])
        max_depth = max(max_depth, d)

    pos: dict[str, tuple[float, float]] = {}
    for depth, ids in by_depth.items():
        for i, nid in enumerate(ids):
            pos[nid] = (float(depth) * 3.0, -(i - len(ids) / 2.0) * 1.4)

    gx = (max_depth + 1) * 3.0
    for i, n in enumerate(global_nodes):
        pos[n["id"]] = (gx, -(i - len(global_nodes) / 2.0) * 1.4)

    return pos


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _resolve(
    parser: ShaderParser, *, shader_id: str, root: str, target: str
) -> tuple[CallGraph, CallGraph, FunctionInfo]:
    """Return ``(full, subtree, enriched_target)`` or exit with a usable message."""
    full = parser.analyze_transitive_dependencies(root)
    if full is None:
        available = ", ".join(fi.name for fi in parser.list_functions())
        raise SystemExit(
            f"ERROR: root function '{root}' not found in shader '{shader_id}'.\n"
            f"Available functions: {available}"
        )
    subtree = parser.analyze_transitive_dependencies(target)
    if subtree is None:
        available = ", ".join(fi.name for fi in parser.list_functions())
        raise SystemExit(
            f"ERROR: target function '{target}' not found in shader '{shader_id}'.\n"
            f"Available functions: {available}"
        )
    if target not in full.functions:
        raise SystemExit(
            f"ERROR: target '{target}' is not reachable from root '{root}'; "
            "the pruning scope would be meaningless."
        )

    # Matches the pipeline's transitive_globals path (run_pipeline._resolve_target).
    return full, subtree, subtree.enrich_target()


def _envelope(
    *,
    form: str,
    shader_id: str,
    slang_path: Path,
    root: str,
    target: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    dims: dict[str, Any],
    extra_counts: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    funcs = [n for n in nodes if n["kind"] == "function"]
    globs = [n for n in nodes if n["kind"] == "global"]
    counts = {
        "functions": len(funcs),
        "globals": len(globs),
        "edges": len(edges),
    }
    counts.update(extra_counts or {})
    return {
        "form": form,
        "shader_id": shader_id,
        "slang_path": str(slang_path),
        "root": root,
        "target": target,
        "counts": counts,
        "nodes": nodes,
        "edges": edges,
        "dims": dims,
    }


def build_graph(
    full: CallGraph,
    subtree: CallGraph,
    enriched: FunctionInfo,
    *,
    shader_id: str,
    slang_path: Path,
    root: str,
    target: str,
) -> dict[str, Any]:
    """The call *graph*: one node per function, shared callees shared."""
    nodes = _function_nodes(full, subtree, root=root, target=target)
    gnodes, gedges = _global_nodes_and_edges(full, enriched)
    edges = _call_edges(full, subtree) + gedges

    return _envelope(
        form="graph",
        shader_id=shader_id,
        slang_path=slang_path,
        root=root,
        target=target,
        nodes=nodes + gnodes,
        edges=edges,
        dims=_dims_block(subtree, enriched),
        extra_counts={
            "in_target_subtree": sum(1 for n in nodes if n["in_target_subtree"]),
            "exclusive": sum(1 for n in nodes if n["exclusive"]),
        },
    )


def build_tree(
    full: CallGraph,
    subtree: CallGraph,
    enriched: FunctionInfo,
    *,
    shader_id: str,
    slang_path: Path,
    root: str,
    target: str,
    include_globals: bool,
    max_depth: int,
) -> dict[str, Any]:
    """The call *tree*: the DAG expanded so every call path is its own node."""
    graph_nodes = _function_nodes(full, subtree, root=root, target=target)
    func_flags = {n["id"]: n for n in graph_nodes}
    gnodes, _ = _global_nodes_and_edges(full, enriched)
    global_types = {n["id"]: n for n in gnodes}

    nodes, edges = _tree_nodes_and_edges(
        full,
        root=root,
        target=target,
        func_flags=func_flags,
        global_types=global_types,
        include_globals=include_globals,
        max_depth=max_depth,
    )

    funcs = [n for n in nodes if n["kind"] == "function"]
    return _envelope(
        form="tree",
        shader_id=shader_id,
        slang_path=slang_path,
        root=root,
        target=target,
        nodes=nodes,
        edges=edges,
        dims=_dims_block(subtree, enriched),
        extra_counts={
            "function_instances": len(funcs),
            "distinct_functions": len({n["function"] for n in funcs}),
            "under_target": sum(1 for n in funcs if n["under_target"]),
            "max_depth": max((n["depth"] for n in nodes), default=0),
            "truncated": sum(1 for n in funcs if n.get("truncated")),
            "recursive": sum(1 for n in funcs if n.get("recursive")),
        },
    )


def _write_form(doc: dict[str, Any], out: Path, *, root: str) -> None:
    stem = doc["form"]
    (out / f"{stem}.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    write_dot(doc, out / f"{stem}.dot")
    write_pdf(doc, out / f"{stem}.pdf", root=root)


def run(
    *,
    shader_id: str,
    target: str,
    root: str,
    mode: str,
    tree_globals: bool,
    max_depth: int,
    out_dir: Optional[Path],
    output_root: Path,
) -> Path:
    shader_config, shader_dir = validate_shader_assets(shader_id)
    slang_path = Path(shader_config.get_slang_path())

    out = out_dir if out_dir is not None else output_root / f"{shader_id}-{target}"
    out.mkdir(parents=True, exist_ok=True)

    device: Optional[spy.Device] = None
    try:
        device = build_device(include_paths=[shader_dir])
        parser = ShaderParser(device, slang_path)
        full, subtree, enriched = _resolve(
            parser, shader_id=shader_id, root=root, target=target
        )
    finally:
        close_device(device)

    common = dict(shader_id=shader_id, slang_path=slang_path, root=root, target=target)

    graph = None
    tree = None
    if mode in ("graph", "both"):
        graph = build_graph(full, subtree, enriched, **common)
        _write_form(graph, out, root=root)
    if mode in ("tree", "both"):
        tree = build_tree(
            full,
            subtree,
            enriched,
            include_globals=tree_globals,
            max_depth=max_depth,
            **common,
        )
        _write_form(tree, out, root=root)

    _report(graph, tree, target=target, root=root, out=out)
    return out


def _report(
    graph: Optional[dict[str, Any]],
    tree: Optional[dict[str, Any]],
    *,
    target: str,
    root: str,
    out: Path,
) -> None:
    reference = graph or tree
    assert reference is not None
    d = reference["dims"]
    lines = [f"{reference['shader_id']} (root '{root}', target '{target}')"]

    if graph is not None:
        c = graph["counts"]
        pruned = [n["id"] for n in graph["nodes"] if n.get("exclusive")]
        shared = [
            n["id"]
            for n in graph["nodes"]
            if n.get("in_target_subtree") and not n.get("exclusive")
        ]
        lines += [
            f"  graph: {c['functions']} functions, {c['globals']} globals, "
            f"{c['edges']} edges",
            f"    pruned (exclusive to target): {', '.join(pruned)}",
            "    in subtree but still used elsewhere: "
            f"{', '.join(shared) if shared else '(none)'}",
        ]

    if tree is not None:
        c = tree["counts"]
        note = ""
        if c.get("truncated"):
            note += f", {c['truncated']} truncated at max depth"
        if c.get("recursive"):
            note += f", {c['recursive']} recursive (not expanded)"
        lines += [
            f"  tree:  {c['function_instances']} call-path instances of "
            f"{c['distinct_functions']} functions, depth {c['max_depth']}{note}",
            f"    instances inside the pruned subtree: {c['under_target']}",
        ]

    lines += [
        f"  surrogate dims: {d['input_floats']} in / {d['output_floats']} out",
        "  globals pulled in from pruned callees: "
        f"{', '.join(d['globals_from_pruned_callees']) or '(none)'}",
        f"  -> {out}",
    ]
    print("\n".join(lines))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Export a shader's call graph with the surrogate's pruning scope "
            "and input/output dimensions (JSON + DOT + PDF)."
        ),
    )
    ap.add_argument("shader_id", type=str, help="Shader id (slangtoys/<id>/).")
    ap.add_argument("target", type=str, help="Target function to be replaced.")
    ap.add_argument(
        "--root",
        type=str,
        default=_DEFAULT_ROOT,
        help=f"Entry point to root the graph at (default: {_DEFAULT_ROOT}).",
    )
    ap.add_argument(
        "--mode",
        choices=("graph", "tree", "both"),
        default="both",
        help=(
            "graph: one node per function (shared callees shared). "
            "tree: the DAG expanded so every call path is its own node — each "
            "occurrence under the target is unambiguously pruned. "
            "Default: both."
        ),
    )
    ap.add_argument(
        "--no-tree-globals",
        action="store_true",
        help="Tree mode: omit the uniform/global leaves (functions only).",
    )
    ap.add_argument(
        "--max-depth",
        type=int,
        default=32,
        help="Tree mode: stop expanding below this depth (default 32).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Explicit output directory (default: output/call_graph/<id>-<target>).",
    )
    ap.add_argument(
        "--output-root",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help="Output root dir (default: output/call_graph).",
    )
    args = ap.parse_args(argv)

    if not re.fullmatch(r"\w+", args.target):
        print("ERROR: target must be a plain function name.", file=sys.stderr)
        return 2

    if args.max_depth < 1:
        print("ERROR: --max-depth must be >= 1.", file=sys.stderr)
        return 2

    run(
        shader_id=args.shader_id,
        target=args.target,
        root=args.root,
        mode=args.mode,
        tree_globals=not args.no_tree_globals,
        max_depth=args.max_depth,
        out_dir=args.out_dir,
        output_root=args.output_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
