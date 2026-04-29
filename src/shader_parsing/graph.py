"""Visualise a :class:`CallGraph` as a directed graph.

Requires ``networkx``.  Install with::

    pip install networkx
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from .types import CallGraph

try:
    import networkx as nx

    _NX_OK = True
except ImportError:
    _NX_OK = False


# ---------------------------------------------------------------------------
# Colour / style tables
# ---------------------------------------------------------------------------

_FUNC_COLORS = {
    "target": "#FFD700",  # gold
    "callee": "#AED6F1",  # light blue
}

_GLOBAL_COLORS = {
    "constant_buffer": "#A9DFBF",  # green
    "shader_state": "#FAD7A0",  # orange
    "texture": "#D7BDE2",  # lavender
    "sampler": "#AED6F1",  # light blue
    "buffer": "#F9E79F",  # yellow
    "unknown": "#CCD1D1",  # grey
}

_EDGE_STYLES = {
    "call": {"edge_color": "#5D6D7E", "style": "solid", "width": 1.5},
    "read": {"edge_color": "#1E8449", "style": "dashed", "width": 1.0},
    "mutate": {"edge_color": "#C0392B", "style": "dashed", "width": 1.0},
}


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _hierarchical_layout(G, root: str) -> dict:
    """Simple BFS-based top-down layout; does not require graphviz."""
    levels: dict[str, int] = {root: 0}
    queue = [root]
    while queue:
        node = queue.pop(0)
        for succ in G.successors(node):
            if succ not in levels:
                levels[succ] = levels[node] + 1
                queue.append(succ)

    # Group by level
    by_level: dict[int, list[str]] = {}
    for node, lvl in levels.items():
        by_level.setdefault(lvl, []).append(node)

    pos: dict[str, tuple[float, float]] = {}
    for lvl, nodes in by_level.items():
        for i, node in enumerate(nodes):
            pos[node] = (i - len(nodes) / 2.0, -lvl)

    # Nodes not reached from root (shouldn't normally happen)
    unreached = [n for n in G.nodes if n not in pos]
    for i, node in enumerate(unreached):
        pos[node] = (i - len(unreached) / 2.0, -(max(by_level.keys(), default=0) + 2))

    return pos


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_call_graph(
    call_graph: CallGraph,
    output_path: Optional[Path | str] = None,
    show: bool = True,
    figsize: tuple[float, float] = (16, 10),
) -> None:
    """Plot *call_graph* as a node-link diagram.

    Parameters
    ----------
    call_graph:
        The graph to visualise (from :meth:`ShaderParser.analyze_transitive_dependencies`).
    output_path:
        If given, save the figure to this path.
    show:
        Call ``plt.show()`` when *True*.
    figsize:
        Matplotlib figure size.
    """
    if not _NX_OK:
        raise ImportError(
            "networkx is required for graph visualisation. "
            "Install it with: pip install networkx"
        )

    G = nx.DiGraph()

    # ── Add function nodes ─────────────────────────────────────────────────
    for name in call_graph.nodes:
        role = "target" if name == call_graph.target_name else "callee"
        G.add_node(name, kind="function", role=role)

    # ── Add global nodes ───────────────────────────────────────────────────
    global_names = set()
    for gu in call_graph.all_globals:
        g = gu.info.name
        G.add_node(g, kind="global", category=gu.info.category, gu=gu)
        global_names.add(g)

    # ── Add call edges ─────────────────────────────────────────────────────
    call_edges = list(dict.fromkeys(call_graph.edges))  # deduplicate
    for caller, callee in call_edges:
        G.add_edge(caller, callee, etype="call")

    # ── Add global-usage edges per function ───────────────────────────────
    for func_name, func_info in call_graph.functions.items():
        for gu in func_info.globals_used:
            g = gu.info.name
            etype = "mutate" if gu.is_mutated and not gu.is_read else "read"
            # Emit separate edges for read + mutate if both
            if gu.is_read:
                G.add_edge(func_name, g, etype="read")
            if gu.is_mutated:
                G.add_edge(func_name, g, etype="mutate")

    # ── Layout ────────────────────────────────────────────────────────────
    func_subgraph = G.subgraph(call_graph.nodes).copy()
    try:
        pos_func = nx.nx_agraph.graphviz_layout(func_subgraph, prog="dot")
    except Exception:
        pos_func = _hierarchical_layout(func_subgraph, call_graph.target_name)

    # Place global nodes to the right, spread vertically
    y_vals = [p[1] for p in pos_func.values()] if pos_func else [0.0]
    y_min, y_max = min(y_vals), max(y_vals)
    x_max = max((p[0] for p in pos_func.values()), default=0.0)
    pos: dict = dict(pos_func)
    for i, g in enumerate(sorted(global_names)):
        frac = i / max(len(global_names) - 1, 1)
        pos[g] = (x_max + 3.0, y_min + frac * (y_max - y_min))

    # ── Compute side-effect and float-only sets ───────────────────────────
    directly_mutating = {
        name
        for name, info in call_graph.functions.items()
        if any(gu.is_mutated for gu in info.globals_used)
    }
    # Build forward adjacency from call edges
    adj: dict[str, set[str]] = {name: set() for name in call_graph.nodes}
    for caller, callee in call_graph.edges:
        adj[caller].add(callee)

    def _reachable(start: str) -> set[str]:
        seen: set[str] = set()
        stack = [start]
        while stack:
            n = stack.pop()
            for nb in adj.get(n, ()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    has_side_effects = {
        name
        for name in call_graph.nodes
        if directly_mutating & ({name} | _reachable(name))
    }

    # ── Draw ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    # Function nodes
    func_node_colors = []
    func_node_edgecolors = []
    func_node_linewidths = []
    for n in call_graph.nodes:
        fi = call_graph.functions.get(n)
        is_float_only = fi.is_float_only if fi is not None else False
        if not is_float_only:
            func_node_colors.append("#AAAAAA")
        else:
            func_node_colors.append(_FUNC_COLORS[G.nodes[n]["role"]])
        if n in has_side_effects:
            func_node_edgecolors.append("#C0392B")
            func_node_linewidths.append(3.0)
        else:
            func_node_edgecolors.append("black")
            func_node_linewidths.append(1.0)

    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=call_graph.nodes,
        node_color=func_node_colors,
        node_size=1800,
        node_shape="o",
        ax=ax,
        edgecolors=func_node_edgecolors,
        linewidths=func_node_linewidths,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        labels={n: n for n in call_graph.nodes},
        font_size=8,
        ax=ax,
    )

    # Global nodes (diamond shape via '*' marker or patch workaround)
    global_node_colors = [
        _GLOBAL_COLORS.get(G.nodes[g].get("category", "unknown"), "#CCD1D1")
        for g in global_names
    ]
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=list(global_names),
        node_color=global_node_colors,
        node_size=1400,
        node_shape="D",
        ax=ax,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        labels={g: g for g in global_names},
        font_size=7,
        ax=ax,
    )

    # Edges by type
    for etype, style in _EDGE_STYLES.items():
        edges_of_type = [
            (u, v) for u, v, d in G.edges(data=True) if d.get("etype") == etype
        ]
        if edges_of_type:
            nx.draw_networkx_edges(
                G,
                pos,
                edgelist=edges_of_type,
                edge_color=style["edge_color"],
                style=style["style"],
                width=style["width"],
                arrows=True,
                arrowsize=15,
                connectionstyle="arc3,rad=0.05",
                ax=ax,
            )

    # ── Legend ────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(
            color=_FUNC_COLORS["target"], label="target function (float-only)"
        ),
        mpatches.Patch(color=_FUNC_COLORS["callee"], label="callee (float-only)"),
        mpatches.Patch(color="#AAAAAA", label="function (non-float)"),
        mpatches.Patch(
            facecolor="white",
            edgecolor="#C0392B",
            linewidth=2,
            label="has side effects",
        ),
        mpatches.Patch(
            color=_GLOBAL_COLORS["constant_buffer"], label="global: constant_buffer"
        ),
        mpatches.Patch(
            color=_GLOBAL_COLORS["shader_state"], label="global: shader_state"
        ),
        mpatches.Patch(
            color=_GLOBAL_COLORS["texture"], label="global: texture/sampler"
        ),
        mpatches.Patch(color=_EDGE_STYLES["call"]["edge_color"], label="call edge"),
        mpatches.Patch(color=_EDGE_STYLES["read"]["edge_color"], label="read global"),
        mpatches.Patch(
            color=_EDGE_STYLES["mutate"]["edge_color"], label="mutate global"
        ),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=8, framealpha=0.9)

    plt.title(f"Call graph rooted at  '{call_graph.target_name}'", pad=12)
    plt.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  Call graph saved: {output_path}")
    if show:
        plt.show()
    plt.close(fig)
