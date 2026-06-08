"""Output-wide dashboard for browsing every run in an output directory.

Usage:
    uv run python visualization/run_index_dashboard.py output/
    uv run python visualization/run_index_dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
    uv run python visualization/run_index_dashboard.py output/ --port 8051
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from pipeline.objectives import build_objective  # noqa: E402
from loader import OutputIndexData, RunIndexData, load_output_index  # noqa: E402
from loader import RunData, _find_wandb_run_dir, _run_index_from_summary  # noqa: E402
from sweep_dashboard import (  # noqa: E402
    _add_constraint_shapes,
    _build_table,
    _compute_error_map_image,
    _encode_image,
    _fmt_ratio,
    _fmt_sci,
    _get_run,
    _make_eval_figure,
    _make_objective_figure,
    _make_pareto_figure,
    _make_training_figure,
    _render_stored_scalar_exr,
    _score_objective_for_run,
    _styles_with_selection,
)


# Display labels for the error-map mode selector.
_ERROR_MODE_LABELS: dict[str, str] = {
    "abs": "Absolute",
    "sqr": "Squared",
    "flip": "FLIP (CPU)",
}


def _default_error_mode_for_trial(trial: Any) -> str:
    """Pick the natural error-map mode for a trial: FLIP for flip runs, squared otherwise."""
    metric = getattr(trial, "metric_name", None) if trial is not None else None
    if isinstance(metric, str) and metric.lower().startswith("flip"):
        return "flip"
    return "sqr"


# ── UI color palette — change these to retheme the entire dashboard ────────
C_BG = "#f8f9fa"  # header / section chrome background
C_BG_WHITE = "#ffffff"  # card / table backgrounds
C_BG_SUBTLE = "#fafafa"  # accordion inner fill
C_BORDER = "#dee2e6"  # primary border
C_BORDER_LIGHT = "#e5e7eb"  # light card borders
C_TEXT = "#1f2937"  # primary text
C_TEXT_SEC = "#374151"  # secondary text
C_TEXT_MUTED = "#555"  # tertiary text
C_TEXT_FAINT = "#888"  # labels / hints
C_ACCENT = "#2563eb"  # link / accent blue
C_ACCENT_GREEN = "#16a34a"  # speedup / positive
C_HIST_REF = "#a78bfa"  # reference histogram bar color
C_HIST_OPT = "#60a5fa"  # optimized histogram bar color
C_HIST_SPEEDUP = "#16a34a"  # speedup annotation color


def _metric_short_label(metric_name: str | None) -> str | None:
    """Return a short uppercase tag for the configured texture metric.

    `mse_gpu` / `mse_cpu` → `MSE`, `flip_gpu` / `flip_cpu` → `FLIP`. Returns
    None when no metric is known so callers can decide on a fallback.
    """
    if not metric_name:
        return None
    head = metric_name.split("_", 1)[0].strip().upper()
    return head or None


_METHOD_LABELS = {"bayes": "BO", "random": "RNG", "grid": "GRID"}
_OPT_LABELS = {"wandb": "W&B", "ax": "Ax"}


def _method_label(strategy: str | None, objective_mode: str | None) -> str:
    base = _METHOD_LABELS.get((strategy or "").lower(), (strategy or "").upper() or "—")
    if base == "BO" and (objective_mode or "").lower() == "multi":
        return "MOBO"
    return base


def _optimizer_label(optimizer: str | None) -> str:
    return _OPT_LABELS.get((optimizer or "").lower(), optimizer or "—")


def _objective_cell(run: Any) -> str:
    """'<METHOD>[ constrained] (<OPT>) : <formula>' — formula omitted for multi.

    Legacy runs without hpo.{strategy,optimizer} fall back to just the formula
    so the cell doesn't read "— (—) : <formula>".
    """
    strategy = getattr(run, "strategy", None)
    optimizer = getattr(run, "optimizer", None)
    objective_mode = getattr(run, "objective_mode", None)

    formula = _fmt_objective(
        {
            "name": getattr(run, "objective_name", None),
            "k": getattr(run, "objective_k", 50.0),
        },
        None,
    )

    if not strategy and not optimizer:
        return (
            formula
            if (objective_mode or "").lower() != "multi"
            else "(multi-objective)"
        )

    parts = [_method_label(strategy, objective_mode)]
    if _has_constraints(run):
        parts.append("constrained")
    parts.append(f"({_optimizer_label(optimizer)})")
    head = " ".join(parts)
    if (objective_mode or "").lower() == "multi":
        return head
    return f"{head} : {formula}"


def _has_constraints(run: Any) -> bool:
    return any(
        getattr(run, key, None) is not None
        for key in ("speedup_min", "error_max", "score_min")
    )


def _fmt_constraints(run: Any) -> str:
    """'speedup ≥ 1.0 · error ≤ 0.01 · score ≥ 0.5' for the active constraints."""
    parts: list[str] = []
    sp = getattr(run, "speedup_min", None)
    er = getattr(run, "error_max", None)
    sc = getattr(run, "score_min", None)
    if sp is not None:
        parts.append(f"speedup ≥ {sp:g}")
    if er is not None:
        parts.append(f"error ≤ {er:g}")
    if sc is not None:
        parts.append(f"score ≥ {sc:g}")
    return " · ".join(parts)


def _shared_constraints(runs: list[Any]) -> dict[str, float | None] | None:
    """Constraint values common to *all* runs, or None when they disagree.

    Used so the comparison Pareto plot only shades a constraint region when
    every compared run actually shares that constraint.
    """
    keys = ("speedup_min", "error_max", "score_min")
    out: dict[str, float | None] = {}
    for key in keys:
        values = {getattr(r, key, None) for r in runs}
        if len(values) != 1:
            return None
        out[key] = next(iter(values))
    return out


def _fmt_objective(obj: Any, metric_name: str | None = None) -> str:
    if obj is None:
        return "—"
    if isinstance(obj, dict):
        name = str(obj.get("name") or "")
        k_val = float(obj.get("k") or 50.0)
    else:
        name = str(obj) if obj else ""
        k_val = 50.0
    if not name:
        return "—"
    try:
        objective = build_objective(name, {"k": k_val})
    except ValueError:
        return name
    metric_tag = _metric_short_label(metric_name)
    suffix = f"  ·  {metric_tag}" if metric_tag else ""
    return f"{objective.equation}{suffix}"


try:
    from sync.orchestrator import RunSyncOrchestrator, SyncError  # type: ignore[import]

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]
    SyncError = Exception  # type: ignore[assignment,misc]

# Module-level orchestrator — set once in build_app(), used in callbacks.
_orchestrator: Any = None

# Temp dir for rendered videos — cleaned up automatically on process exit.
_temp_video_dir: Path = Path(tempfile.mkdtemp(prefix="dash_video_"))
atexit.register(shutil.rmtree, str(_temp_video_dir), ignore_errors=True)

# Running render subprocesses keyed by "run_path::trial_id".
_render_procs: dict[str, subprocess.Popen] = {}


_BACKEND_BADGES = {
    "mlp": {"icon": "🧠", "label": "MLP", "background": "#e8f0fe", "color": "#1d4ed8"},
    "lut": {"icon": "📊", "label": "LUT", "background": "#fff4db", "color": "#b45309"},
    "pysr": {
        "icon": "🔣",
        "label": "PySR",
        "background": "#ecfdf5",
        "color": "#047857",
    },
}
_SIGNATURE_QUALIFIERS = {
    "const",
    "in",
    "inout",
    "out",
    "uniform",
    "column_major",
    "row_major",
}


def _video_key(run_path: str, trial_id: str | None) -> str:
    return f"{Path(run_path).name}__{trial_id or 'best'}"


def _video_path(run_path: str, trial_id: str | None) -> Path:
    return _temp_video_dir / f"{_video_key(run_path, trial_id)}.mp4"


def _resolve_video_trial_id(run_path: str, selected_row: int | None) -> str | None:
    if selected_row is None:
        return None
    try:
        run = _get_run(run_path)
        if 0 <= selected_row < len(run.trials):
            return run.trials[selected_row].trial_id
    except Exception:
        pass
    return None


def _fmt_duration(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}s"


def _duration_axis_unit(total_seconds: float) -> tuple[str, float]:
    if total_seconds >= 3600:
        return "hours", 3600.0
    if total_seconds >= 60:
        return "minutes", 60.0
    return "seconds", 1.0


def _top_duration_segments(
    segments: list[tuple[str, float, str]], *, limit: int = 4
) -> list[tuple[str, float, str]]:
    ranked = sorted(
        (
            (index, label, value, color)
            for index, (label, value, color) in enumerate(segments)
        ),
        key=lambda item: (-item[2], item[0]),
    )
    selected = [(label, value, color) for _, label, value, color in ranked[:limit]]
    other = sum(value for _, _, value, _ in ranked[limit:])
    if other > 0:
        selected.append(("Other", other, "#9ca3af"))
    return selected


_STATUS_LABELS = {
    "succeeded": "Succeeded",
    "success": "Succeeded",
    "constraint_violated": "Constraint violated",
    "error": "Error",
    "failure": "Error",
    "remote": "Remote",
}


def _fmt_status(value: str) -> str:
    return _STATUS_LABELS.get((value or "").lower(), (value or "").capitalize())


def _fmt_count(value: int | float | None) -> str:
    return "—" if value is None else f"{int(value):,}"


def _fmt_interval(value: Any) -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return "—"

    start, end = value
    if start is None or end is None:
        return "—"
    if start == end:
        return f"point {_fmt_duration(float(start))}"
    return f"{_fmt_duration(float(start))} – {_fmt_duration(float(end))}"


def _fmt_scalar(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _fmt_config_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt_scalar(item) for item in value)
    return _fmt_scalar(value)


def _fmt_range_value(min_value: Any, max_value: Any) -> str:
    if min_value is None or max_value is None:
        return "—"
    if min_value == max_value:
        return _fmt_scalar(min_value)
    return f"{_fmt_scalar(min_value)} – {_fmt_scalar(max_value)}"


def _action_button_style(*, accent: str = "#fff") -> dict[str, str]:
    return {
        "display": "inline-flex",
        "alignItems": "center",
        "justifyContent": "center",
        "padding": "6px 10px",
        "border": "1px solid #cfd4dc",
        "borderRadius": "999px",
        "background": accent,
        "fontSize": "12px",
        "fontWeight": "600",
        "color": "#1f2937",
        "cursor": "pointer",
        "textDecoration": "none",
        "lineHeight": "1.2",
    }


def _remote_badge() -> html.Span:
    return html.Span(
        "☁ Remote",
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "padding": "3px 10px",
            "borderRadius": "999px",
            "fontSize": "12px",
            "fontWeight": "700",
            "background": "#e0f2fe",
            "color": "#0369a1",
        },
    )


def _backend_badge(backend: str) -> html.Span:
    meta = _BACKEND_BADGES.get(
        backend.lower(),
        {
            "icon": "⚙️",
            "label": backend.upper() if backend else "BACKEND",
            "background": "#f3f4f6",
            "color": "#374151",
        },
    )
    return html.Span(
        f"{meta['icon']} {meta['label']}",
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "gap": "6px",
            "padding": "3px 10px",
            "borderRadius": "999px",
            "fontSize": "12px",
            "fontWeight": "700",
            "background": meta["background"],
            "color": meta["color"],
        },
    )


def _relative_run_path(run_dir: Path) -> str:
    try:
        return str(run_dir.relative_to(Path.cwd()))
    except ValueError:
        return str(run_dir)


def _open_run_folder(run_dir: Path) -> None:
    folder = str(run_dir.resolve())
    if sys.platform.startswith("win") and hasattr(os, "startfile"):
        os.startfile(folder)  # type: ignore[attr-defined]
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", folder])
        return
    subprocess.Popen(["xdg-open", folder])


def _is_vector_type(type_name: str) -> int:
    match = re.fullmatch(r"(?:float|half|double|int|uint|bool)(?:([2-4]))?", type_name)
    if match is None:
        return 1
    suffix = match.group(1)
    return int(suffix) if suffix else 1


def _signature_details(run: RunData) -> dict[str, Any]:
    shader_dir = run.run_dir / "shaders"
    target_name = run.target_function
    pattern = re.compile(
        rf"^\s*(?P<return>[A-Za-z_][\w<>0-9]*)\s+{re.escape(target_name)}\s*\((?P<params>[^)]*)\)"
    )

    for shader_path in sorted(shader_dir.glob("*.slang")):
        try:
            text = shader_path.read_text()
        except OSError:
            continue

        for line in text.splitlines():
            match = pattern.match(line)
            if match is None:
                continue

            return_type = match.group("return")
            params = match.group("params").strip()
            param_specs: list[str] = []
            input_dims = 0

            if params and params != "void":
                for raw_param in params.split(","):
                    tokens = [token for token in raw_param.strip().split() if token]
                    if not tokens:
                        continue
                    param_name = tokens[-1].rstrip(",")
                    type_tokens = [
                        token
                        for token in tokens[:-1]
                        if token not in _SIGNATURE_QUALIFIERS
                    ]
                    param_type = " ".join(type_tokens) or "float"
                    input_dims += _is_vector_type(param_type)
                    param_specs.append(f"{param_name}: {param_type}")

            return {
                "signature": f"{target_name}({', '.join(param_specs)}) -> {return_type}",
                "input_dims": input_dims,
                "output_dims": _is_vector_type(return_type),
                "param_names": [spec.split(":", 1)[0] for spec in param_specs],
                "param_types": [spec.split(":", 1)[1].strip() for spec in param_specs],
                "source": shader_path.name,
            }

    return {
        "signature": f"{target_name}(...) -> ?",
        "input_dims": None,
        "output_dims": None,
        "param_names": [],
        "param_types": [],
        "source": None,
    }


def _config_item(label: str, value: Any, *, varying: bool = False) -> html.Div:
    value_text = "varying" if varying else _fmt_config_value(value)
    return html.Div(
        [
            html.Span(label, style={"color": "#666", "minWidth": "130px"}),
            html.Span(
                value_text,
                style={
                    "fontWeight": "700",
                    "color": "#b42318" if varying else "#222",
                    "textAlign": "right",
                },
            ),
        ],
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "gap": "12px",
            "fontSize": "12px",
            "lineHeight": "1.4",
        },
    )


def _config_card(title: str, items: list[html.Div]) -> html.Div:
    return html.Div(
        [
            html.Div(title, style={"fontWeight": "700", "marginBottom": "8px"}),
            html.Div(items, style={"display": "grid", "gap": "6px"}),
        ],
        style={
            "flex": "1 1 260px",
            "minWidth": "260px",
            "padding": "12px",
            "border": "1px solid #e5e7eb",
            "borderRadius": "10px",
            "background": "#fff",
        },
    )


def _expand_dimension_labels(signature: dict[str, Any], total_dims: int) -> list[str]:
    param_names = signature.get("param_names", []) or []
    param_types = signature.get("param_types", []) or []
    labels: list[str] = []

    for param_name, param_type in zip(param_names, param_types, strict=False):
        dim_count = _is_vector_type(str(param_type))
        if dim_count <= 1:
            labels.append(str(param_name))
            continue

        suffixes = ["x", "y", "z", "w"]
        for index in range(dim_count):
            suffix = suffixes[index] if index < len(suffixes) else str(index)
            labels.append(f"{param_name}.{suffix}")

    if len(labels) > total_dims:
        return labels[:total_dims]

    while len(labels) < total_dims:
        labels.append(f"dim {len(labels)}")
    return labels


def _dataset_ranges_table(signature: dict[str, Any], run: RunData) -> Any:
    stats = run.dataset_stats
    if stats is None:
        return html.Div(
            "No saved collection stats were found for this run.",
            style={"color": "#888", "fontStyle": "italic", "fontSize": "12px"},
        )

    total_dims = max(
        len(stats.train_min),
        len(stats.train_max),
        len(stats.validation_min),
        len(stats.validation_max),
        (stats.fan_in or 0) + (stats.fan_out or 0),
    )
    labels = _expand_dimension_labels(signature, total_dims)

    rows: list[html.Tr] = [
        html.Tr(
            [
                html.Th("dimension", style=_dataset_table_header_style()),
                html.Th("train min/max", style=_dataset_table_header_style()),
                html.Th("validation min/max", style=_dataset_table_header_style()),
            ]
        )
    ]
    for index, label in enumerate(labels):
        train_min = stats.train_min[index] if index < len(stats.train_min) else None
        train_max = stats.train_max[index] if index < len(stats.train_max) else None
        validation_min = (
            stats.validation_min[index] if index < len(stats.validation_min) else None
        )
        validation_max = (
            stats.validation_max[index] if index < len(stats.validation_max) else None
        )
        rows.append(
            html.Tr(
                [
                    html.Td(label, style=_dataset_table_cell_style("#374151")),
                    html.Td(
                        _fmt_range_value(train_min, train_max),
                        style=_dataset_table_cell_style(),
                    ),
                    html.Td(
                        _fmt_range_value(validation_min, validation_max),
                        style=_dataset_table_cell_style(),
                    ),
                ]
            )
        )

    return html.Table(
        rows,
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "fontSize": "11px",
        },
    )


def _dataset_table_header_style() -> dict[str, Any]:
    return {
        "textAlign": "left",
        "padding": "4px 6px",
        "borderBottom": "1px solid #d1d5db",
        "color": "#6b7280",
        "fontWeight": "700",
    }


def _dataset_table_cell_style(color: str = "#111827") -> dict[str, Any]:
    return {
        "padding": "4px 6px",
        "borderBottom": "1px solid #f1f5f9",
        "color": color,
        "verticalAlign": "top",
        "whiteSpace": "nowrap",
    }


def _dataset_card(run: RunData) -> html.Div:
    dataset = run.config.get("dataset", {}) or {}
    config_rows = [
        _config_item("train samples", dataset.get("train_samples")),
        _config_item("validation samples", dataset.get("validation_samples")),
        _config_item("time interval", _fmt_interval(dataset.get("time_interval"))),
        _config_item("frames requested", dataset.get("max_collection_renders")),
    ]
    return _config_card("Dataset", config_rows)


def _dataset_stats_section(run: RunData, signature: dict[str, Any]) -> html.Details:
    stats = run.dataset_stats
    collection_rows: list[html.Div] = [
        _config_item(
            "frames rendered",
            stats.frames_rendered if stats is not None else None,
        ),
        _config_item(
            "collection duration",
            _fmt_duration(stats.collection_duration_s) if stats is not None else None,
        ),
    ]

    # Build iTime timeline source label.
    timeline_source: str | None = None
    if stats is not None and stats.frames_rendered:
        if stats.itimes_per_frame:
            timeline_source = "W&B"
        else:
            dataset_cfg = run.config.get("dataset", {}) or {}
            if dataset_cfg.get("time_interval") is not None:
                timeline_source = "reconstructed from seed"

    timeline_section = html.Div(
        [
            html.Div(
                [
                    html.Span(
                        "Frame timeline",
                        style={"fontWeight": "700"},
                    ),
                    *(
                        [
                            html.Span(
                                f"({timeline_source})",
                                style={
                                    "color": C_TEXT_FAINT,
                                    "fontSize": "10px",
                                    "marginLeft": "6px",
                                },
                            )
                        ]
                        if timeline_source
                        else []
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "baseline",
                    "gap": "4px",
                    "marginBottom": "4px",
                },
            ),
            dcc.Graph(
                figure=_make_frame_timeline_figure(run),
                config={"displayModeBar": False},
                style={"height": "110px"},
            ),
        ],
        style={"paddingTop": "10px"},
    )

    return html.Details(
        [
            html.Summary(
                "Dataset collection stats",
                style={"fontWeight": "700", "cursor": "pointer", "fontSize": "12px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                "Collection stats",
                                style={"fontWeight": "700", "marginBottom": "8px"},
                            ),
                            html.Div(
                                collection_rows, style={"display": "grid", "gap": "6px"}
                            ),
                        ],
                        style={"flex": "1 1 220px", "minWidth": "220px"},
                    ),
                    html.Div(
                        [
                            html.Div(
                                "Value ranges",
                                style={"fontWeight": "700", "marginBottom": "8px"},
                            ),
                            _dataset_ranges_table(signature, run),
                        ],
                        style={
                            "flex": "1 1 360px",
                            "minWidth": "320px",
                            "paddingLeft": "14px",
                            "borderLeft": "1px solid #e5e7eb",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "gap": "14px",
                    "flexWrap": "wrap",
                    "paddingTop": "10px",
                },
            ),
            timeline_section,
        ],
        open=False,
        style={
            "padding": "6px 10px",
            "margin": "0 16px 6px",
            "border": "1px solid #ddd",
            "borderRadius": "6px",
            "background": "#fafafa",
            "fontSize": "12px",
        },
    )


def _detail_header_children(run: RunData, signature: dict[str, Any]) -> list:
    shader_url = f"https://www.shadertoy.com/view/{run.shader_id}"
    relative_run_path = _relative_run_path(run.run_dir)

    header_links: list[Any] = [
        dcc.Clipboard(
            id="copy-run-path-clipboard",
            content=relative_run_path,
            children="Copy run-dir path",
            title="Copy relative run-dir path",
            style=_action_button_style(),
        ),
        html.A(
            "Shadertoy",
            href=shader_url,
            target="_blank",
            style=_action_button_style(),
        ),
    ]

    if run.sweep_id and run.wandb_entity and run.wandb_project:
        header_links.append(
            html.A(
                "W&B sweep ↗",
                href=f"https://wandb.ai/{run.wandb_entity}/{run.wandb_project}/sweeps/{run.sweep_id}",
                target="_blank",
                style={
                    "padding": "6px 10px",
                    "border": "1px solid #cfd4dc",
                    "borderRadius": "999px",
                    "background": "#fff",
                    "fontSize": "12px",
                    "textDecoration": "none",
                    "color": "#1f2937",
                },
            )
        )

    return [
        html.Div(
            [
                html.Span(run.run_id, style={"fontSize": "15px", "fontWeight": "800"}),
                _backend_badge(run.backend),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "8px",
                "flexWrap": "wrap",
            },
        ),
        html.Div(
            [
                html.Span(
                    f"shader {run.shader_id} · target {run.target_function} · trials {len(run.trials)} · best {run.best_trial_id or '—'}",
                    style={"color": "#555", "fontSize": "11px"},
                )
            ]
        ),
        html.Div(
            [
                html.Span(
                    [
                        html.Span("Sig: ", style={"color": "#888"}),
                        html.Span(signature["signature"], style={"fontWeight": "700"}),
                        html.Span(
                            f"  ·  in {signature['input_dims'] if signature['input_dims'] is not None else '—'}"
                            f"  ·  out {signature['output_dims'] if signature['output_dims'] is not None else '—'}"
                            f"  ·  src {signature['source'] or '—'}",
                            style={"color": "#888"},
                        ),
                    ],
                    style={"fontSize": "11px"},
                ),
            ],
            style={"display": "flex", "alignItems": "center", "flexWrap": "wrap"},
        ),
        html.Div(
            header_links,
            style={
                "display": "flex",
                "gap": "6px",
                "flexWrap": "wrap",
                "marginTop": "2px",
            },
        ),
    ]


def _config_sections(run: RunData) -> list:
    """Return [run-config Details, dataset-stats Details] for the config panel."""
    signature = _signature_details(run)
    config = run.config
    # New schema: model.{type, mlp, lut}; legacy fallback: optimization.{backend, model_defaults, lut_defaults}.
    model_section = config.get("model") or {}
    optimization = config.get("optimization", {}) or {}
    evaluation = config.get("evaluation", {}) or {}
    backend = (
        model_section.get("type") or optimization.get("backend") or run.backend or ""
    ).lower()
    varied_keys = set(run.varied_hparam_keys)

    if backend == "lut":
        model_cfg = model_section.get("lut") or optimization.get("lut_defaults") or {}
        model_rows = [
            _config_item(
                "resolution",
                model_cfg.get("resolution"),
                varying="resolution" in varied_keys,
            ),
            _config_item(
                "sampling", model_cfg.get("sampling"), varying="sampling" in varied_keys
            ),
            _config_item(
                "filling strategy",
                model_cfg.get("filling_strategy"),
                varying="filling_strategy" in varied_keys,
            ),
            _config_item("domain", model_cfg.get("domain")),
        ]
    elif backend == "pysr":
        model_cfg = model_section.get("pysr") or {}
        model_rows = [
            _config_item("iterations", model_cfg.get("niterations")),
            _config_item("max size", model_cfg.get("maxsize")),
            _config_item("binary ops", model_cfg.get("binary_operators")),
            _config_item("unary ops", model_cfg.get("unary_operators")),
            _config_item("multi-output", model_cfg.get("multi_output_strategy")),
            _config_item("fit subsample", model_cfg.get("fit_subsample")),
        ]
    else:
        model_cfg = model_section.get("mlp") or optimization.get("model_defaults") or {}
        model_rows = [
            _config_item(
                "hidden layers",
                model_cfg.get("hidden_layers"),
                varying="hidden_layers" in varied_keys,
            ),
            _config_item(
                "hidden width",
                model_cfg.get("hidden_width"),
                varying="hidden_width" in varied_keys,
            ),
            _config_item("loss", model_cfg.get("loss"), varying="loss" in varied_keys),
            _config_item(
                "frequency encoding",
                model_cfg.get("frequency_encoding_freqs"),
                varying="frequency_encoding_freqs" in varied_keys,
            ),
            _config_item(
                "learning rate",
                model_cfg.get("learning_rate"),
                varying="learning_rate" in varied_keys,
            ),
        ]

    trajectory = evaluation.get("trajectory", {}) or {}
    evaluation_rows = [
        _config_item("trajectory samples", trajectory.get("num_samples")),
        _config_item(
            "trajectory time interval", _fmt_interval(trajectory.get("time_interval"))
        ),
        _config_item("warmup frames", evaluation.get("warmup_per_step")),
        _config_item("measurement frames", evaluation.get("measurement_frames")),
    ]

    config_details = html.Details(
        [
            html.Summary(
                "Run config snapshot",
                style={"fontWeight": "700", "cursor": "pointer", "fontSize": "12px"},
            ),
            html.Div(
                [
                    _dataset_card(run),
                    _config_card(
                        {"lut": "LUT", "pysr": "PySR"}.get(backend, "Model"),
                        model_rows,
                    ),
                    _config_card("Evaluation", evaluation_rows),
                ],
                style={
                    "display": "flex",
                    "gap": "10px",
                    "flexWrap": "wrap",
                    "paddingTop": "8px",
                },
            ),
        ],
        open=False,
        style={
            "padding": "6px 10px",
            "margin": "0 16px 6px",
            "border": "1px solid #ddd",
            "borderRadius": "6px",
            "background": "#fafafa",
            "fontSize": "12px",
        },
    )

    return [config_details, _dataset_stats_section(run, signature)]


def _parse_sort_value(column_id: str, value: Any) -> Any:
    if value in (None, "", "—"):
        return None

    if column_id == "started_at":
        return value
    if column_id == "total_duration_s" and isinstance(value, str):
        return float(value.rstrip("s"))
    if column_id in {"error", "speedup"} and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return value


def _sort_rows(rows: list[dict], sort_by: list[dict]) -> list[dict]:
    sorted_rows = list(rows)
    for sort_spec in reversed(sort_by or []):
        column_id = sort_spec["column_id"]
        direction = sort_spec.get("direction", "asc")
        reverse = direction == "desc"

        present_rows = [
            row
            for row in sorted_rows
            if _parse_sort_value(column_id, row.get(column_id)) is not None
        ]
        missing_rows = [
            row
            for row in sorted_rows
            if _parse_sort_value(column_id, row.get(column_id)) is None
        ]
        present_rows.sort(
            key=lambda row: _parse_sort_value(column_id, row.get(column_id)),
            reverse=reverse,
        )
        sorted_rows = present_rows + missing_rows
    return sorted_rows


def _placeholder_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#888"),
    )
    figure.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return figure


def _make_perf_histogram(run: RunData, trial_id: str | None) -> go.Figure:
    """Histogram of reference vs inference render times for one trial."""
    # Resolve trial — prefer explicit selection, fall back to best trial.
    target_id = trial_id or run.best_trial_id
    trial = next((t for t in run.trials if t.trial_id == target_id), None)
    if trial is None and run.trials:
        trial = run.trials[0]

    fig = go.Figure()

    if trial is None or not trial.performance_history:
        fig.add_annotation(
            text="No performance data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=200,
            margin=dict(l=40, r=10, t=30, b=30),
        )
        return fig

    ph = trial.performance_history
    ref_vals = [
        h["perf/reference/mean_ms"] for h in ph if "perf/reference/mean_ms" in h
    ]
    inf_vals = [
        h["perf/inference/mean_ms"] for h in ph if "perf/inference/mean_ms" in h
    ]

    if not ref_vals or not inf_vals:
        fig.add_annotation(
            text="No timing data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=200,
            margin=dict(l=40, r=10, t=30, b=30),
        )
        return fig

    import numpy as np

    ref_arr = np.array(ref_vals)
    inf_arr = np.array(inf_vals)
    speedup = (
        float(np.mean(ref_arr) / np.mean(inf_arr)) if np.mean(inf_arr) > 0 else 0.0
    )

    all_vals = list(ref_vals) + list(inf_vals)
    lo, hi = min(all_vals), max(all_vals)
    span = hi - lo or 1.0
    nbins = 20

    fig.add_trace(
        go.Histogram(
            x=ref_vals,
            name="Reference",
            xbins=dict(
                start=lo - span * 0.05, end=hi + span * 0.05, size=span * 1.1 / nbins
            ),
            marker=dict(
                color=C_HIST_REF, opacity=0.45, line=dict(color=C_HIST_REF, width=1.5)
            ),
            histnorm="percent",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=inf_vals,
            name="Optimized",
            xbins=dict(
                start=lo - span * 0.05, end=hi + span * 0.05, size=span * 1.1 / nbins
            ),
            marker=dict(
                color=C_HIST_OPT, opacity=0.45, line=dict(color=C_HIST_OPT, width=1.5)
            ),
            histnorm="percent",
        )
    )

    # Vertical mean lines
    for val, color in [
        (float(np.mean(ref_arr)), C_HIST_REF),
        (float(np.mean(inf_arr)), C_HIST_OPT),
    ]:
        fig.add_vline(x=val, line_width=1.5, line_dash="dash", line_color=color)

    label = trial.wandb_run_name or trial.trial_id
    _axis = dict(
        showline=True,
        linewidth=1,
        linecolor="#d1d5db",
        mirror=True,
        showgrid=True,
        gridcolor="#f0f0f0",
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Render time (ms)",
        yaxis_title="Frequency (%)",
        xaxis=_axis,
        yaxis=_axis,
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        template="plotly_white",
        height=220,
        margin=dict(l=45, r=10, t=40, b=35),
        title=dict(
            text=f"{speedup:.2f}× speedup  ·  {label}",
            font=dict(size=11, color=C_ACCENT_GREEN),
            x=0,
            xanchor="left",
        ),
        uirevision=run.run_id,
    )
    return fig


def _reconstruct_itimes_from_config(run: RunData) -> list[float]:
    """Replay TimeUniformSampler RNG to reconstruct per-frame iTime values."""
    import numpy as np

    dataset_cfg = run.config.get("dataset", {}) or {}
    time_interval = dataset_cfg.get("time_interval")
    seed = dataset_cfg.get("random_seed")
    frames = (run.dataset_stats.frames_rendered or 0) if run.dataset_stats else 0
    if not time_interval or len(time_interval) != 2 or frames <= 0:
        return []
    min_t, max_t = float(time_interval[0]), float(time_interval[1])
    rng = np.random.default_rng(seed)
    return [float(rng.uniform(min_t, max_t)) for _ in range(frames)]


def _make_frame_timeline_figure(run: RunData) -> go.Figure:
    """Spike chart of per-frame iTime values with sample-count heights."""
    import numpy as np

    stats = run.dataset_stats
    dataset_cfg = run.config.get("dataset", {}) or {}
    time_interval = dataset_cfg.get("time_interval")

    itimes = stats.itimes_per_frame if stats else []
    samples = stats.samples_per_frame if stats else []

    # Fallback: reconstruct iTime from config seed if W&B data not available.
    if not itimes and stats and stats.frames_rendered:
        itimes = _reconstruct_itimes_from_config(run)

    fig = go.Figure()

    if not itimes:
        fig.add_annotation(
            text="No frame timing data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=11, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=90,
            margin=dict(l=45, r=10, t=6, b=30),
        )
        return fig

    n = len(itimes)
    # Normalise sample counts to [0, 1] for spike heights; fall back to equal heights.
    if samples and len(samples) == n:
        arr = np.array(samples, dtype=float)
        max_s = arr.max()
        heights = (arr / max_s).tolist() if max_s > 0 else [1.0] * n
        hover = [f"iTime: {t:.3f}s<br>samples: {s:,}" for t, s in zip(itimes, samples)]
        have_counts = True
    else:
        heights = [1.0] * n
        hover = [f"iTime: {t:.3f}s" for t in itimes]
        have_counts = False

    # Draw spikes as individual shapes (lines from y=0 to y=height).
    for t, h in zip(itimes, heights):
        fig.add_shape(
            type="line",
            x0=t,
            x1=t,
            y0=0,
            y1=h,
            line=dict(color=C_ACCENT_GREEN, width=1.5),
        )

    # Invisible scatter for hover tooltips.
    fig.add_trace(
        go.Scatter(
            x=itimes,
            y=heights,
            mode="markers",
            marker=dict(size=5, color=C_ACCENT_GREEN, opacity=0.7),
            hovertext=hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Interval boundary lines from config.
    if time_interval and len(time_interval) == 2:
        for boundary in time_interval:
            fig.add_vline(
                x=float(boundary),
                line_width=1.5,
                line_dash="dash",
                line_color="#94a3b8",
            )

    x_range_lo = float(time_interval[0]) if time_interval else min(itimes)
    x_range_hi = float(time_interval[1]) if time_interval else max(itimes)
    padding = (x_range_hi - x_range_lo) * 0.03 or 0.5

    y_axis_title = "samples (norm.)" if have_counts else ""
    fig.update_layout(
        template="plotly_white",
        height=110,
        margin=dict(l=45 if have_counts else 10, r=10, t=6, b=28),
        xaxis=dict(
            title=dict(text="iTime (s)", font=dict(size=10)),
            range=[x_range_lo - padding, x_range_hi + padding],
            showgrid=True,
            gridcolor="#f0f0f0",
            showline=True,
            linewidth=1,
            linecolor="#d1d5db",
            tickfont=dict(size=9),
        ),
        yaxis=dict(
            title=dict(text=y_axis_title, font=dict(size=9)),
            range=[0, 1.15],
            showgrid=False,
            showticklabels=have_counts,
            tickvals=[0, 0.5, 1.0],
            ticktext=["0", "50%", "100%"],
            tickfont=dict(size=8),
        ),
        plot_bgcolor=C_BG_WHITE,
    )
    return fig


def _load_trial_wandb_summaries(run: RunData) -> dict[str, dict]:
    """Read wandb-summary.json per trial. Returns {trial_id: summary_dict}."""
    wandb_dir = run.run_dir / "wandb"
    result: dict[str, dict] = {}
    if not wandb_dir.exists():
        return result
    for trial in run.trials:
        match = _find_wandb_run_dir(wandb_dir, trial.trial_id)
        if match is None:
            continue
        summary_path = match / "files" / "wandb-summary.json"
        if summary_path.exists():
            try:
                with open(summary_path) as f:
                    result[trial.trial_id] = json.load(f)
            except Exception:
                pass
    return result


def _make_duration_breakdown_figure(run: RunData) -> go.Figure:
    """Horizontal stacked bar: collection | trial generation | training | evaluation | other."""
    total = None
    trial_gen = 0.0
    try:
        with open(run.run_dir / "summary.json") as f:
            _s = json.load(f)
            total = _s.get("total_duration_s")
            trial_gen = float(
                (_s.get("sweep") or {}).get("trial_generation_duration_s") or 0.0
            )
    except Exception:
        pass

    collection = (
        (run.dataset_stats.collection_duration_s or 0.0) if run.dataset_stats else 0.0
    )

    wandb_summaries = _load_trial_wandb_summaries(run)
    training_total = 0.0
    eval_total = 0.0
    for tid, ws in wandb_summaries.items():
        training_total += float(
            ws.get("train/total_duration_s") or ws.get("train/duration_s") or 0.0
        )
        eval_total += float(ws.get("eval/total_duration_s") or 0.0)

    known = collection + trial_gen + training_total + eval_total
    other = max(0.0, (total or known) - known) if total is not None else 0.0
    grand = collection + trial_gen + training_total + eval_total + other or 1.0

    def _pct(v: float) -> str:
        return f"{v / grand * 100:.1f}%"

    def _hms(v: float) -> str:
        h = int(v // 3600)
        m = int((v % 3600) // 60)
        s = v % 60
        if h:
            return f"{h}h {m}m {s:.0f}s"
        if m:
            return f"{m}m {s:.0f}s"
        return f"{s:.1f}s"

    segments = [
        ("Collection", collection, "#16a34a"),
        ("Trial generation", trial_gen, "#8b5cf6"),
        ("Training", training_total, "#2563eb"),
        ("Evaluation", eval_total, "#f59e0b"),
        ("Other", other, "#9ca3af"),
    ]

    total_seconds = total if total is not None else grand
    axis_title, axis_scale = _duration_axis_unit(total_seconds)

    fig = go.Figure()
    for label, value, color in segments:
        if value <= 0:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                x=[value / axis_scale],
                y=["Run duration"],
                orientation="h",
                marker_color=color,
                hovertemplate=(
                    f"<b>{label}</b><br>{_hms(value)}<br>{_pct(value)}<extra></extra>"
                ),
                text=f"{label}<br>{_hms(value)} ({_pct(value)})",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=11, color="#fff"),
            )
        )

    n_trials = len(run.trials)
    subtitle = f"total {_hms(total or grand)}  ·  {n_trials} trial{'s' if n_trials != 1 else ''}"
    if not wandb_summaries:
        subtitle += (
            "  ·  (W&B summaries not found — training/eval durations unavailable)"
        )

    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=160,
        title=dict(
            text=subtitle, font=dict(size=11, color=C_TEXT_MUTED), x=0, xanchor="left"
        ),
        xaxis=dict(
            title=dict(text=axis_title, standoff=18),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#f0f0f0",
        ),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=-0.42, yanchor="top", font=dict(size=11)),
        showlegend=True,
        uirevision=run.run_id,
        margin=dict(l=10, r=10, t=36, b=40),
    )
    return fig


# Fine CPU-profile regions (logged by train_model as
# cpu_profile/train/<region>/total_s) in stacked-plot order, with display
# labels and colors.
_CPU_PROFILE_REGIONS: list[tuple[str, str, str]] = [
    ("permutation", "Permutation", "#16a34a"),
    ("record_cmd", "Record cmd", "#2563eb"),
    ("train_dispatch", "Train dispatch + readback", "#7c3aed"),
    ("validation", "Validation + readback", "#f59e0b"),
    ("early_stopping", "Early stopping", "#db2777"),
    ("aggregate_region_means", "Aggregate GPU regions", "#0891b2"),
    ("wandb_log", "W&B log (metrics)", "#65a30d"),
    ("profile_log", "W&B log (profile)", "#9333ea"),
]


def _cpu_profile_level(run: RunData) -> str:
    """CPU profiling level recorded in the run config ('off' | 'coarse' | 'fine')."""
    profiling = run.config.get("profiling") or {}
    return str(profiling.get("cpu_level", "off")).strip().lower()


def _make_training_cpu_breakdown_figure(run: RunData, *, scope: str) -> go.Figure:
    """Stacked bar of the fine per-region CPU totals inside training.

    ``scope`` is ``"sum"`` (region totals summed across every trial, mirroring
    the top-level duration plot) or ``"best"`` (the run's best trial only).
    "Other" = training wall-clock total − Σ measured regions, so a small Other
    means the regions account for the epoch CPU time.
    """
    wandb_summaries = _load_trial_wandb_summaries(run)

    if scope == "best":
        target = run.best_trial_id or (run.trials[0].trial_id if run.trials else None)
        summaries = (
            {target: wandb_summaries[target]} if target in wandb_summaries else {}
        )
        title_scope = f"best trial · {target}" if target else "best trial"
    else:
        summaries = wandb_summaries
        title_scope = f"summed over {len(summaries)} trial(s)"

    region_totals: dict[str, float] = {key: 0.0 for key, _, _ in _CPU_PROFILE_REGIONS}
    training_total = 0.0
    for ws in summaries.values():
        training_total += float(
            ws.get("train/total_duration_s") or ws.get("train/duration_s") or 0.0
        )
        for key, _, _ in _CPU_PROFILE_REGIONS:
            region_totals[key] += float(
                ws.get(f"cpu_profile/train/{key}/total_s") or 0.0
            )

    measured = sum(region_totals.values())
    other = max(0.0, training_total - measured)
    grand = training_total or (measured + other) or 1.0
    axis_title, axis_scale = _duration_axis_unit(grand)

    if measured <= 0.0:
        fig = go.Figure()
        fig.add_annotation(
            text="No CPU profiling data for this run",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=C_TEXT_FAINT),
        )
        fig.update_layout(
            template="plotly_white",
            height=160,
            margin=dict(l=10, r=10, t=36, b=10),
        )
        return fig

    def _pct(v: float) -> str:
        return f"{v / grand * 100:.1f}%"

    def _hms(v: float) -> str:
        m = int(v // 60)
        s = v % 60
        return f"{m}m {s:.0f}s" if m else f"{s:.2f}s"

    segments = _top_duration_segments(
        [
            (label, region_totals[key], color)
            for key, label, color in _CPU_PROFILE_REGIONS
        ]
    )

    fig = go.Figure()
    for label, value, color in segments:
        if value <= 0:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                x=[value / axis_scale],
                y=["Training CPU time"],
                orientation="h",
                marker_color=color,
                hovertemplate=(
                    f"<b>{label}</b><br>{_hms(value)}<br>{_pct(value)}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=170,
        title=dict(
            text=f"training CPU breakdown ({title_scope})  ·  total {_hms(grand)}",
            font=dict(size=11, color=C_TEXT_MUTED),
            x=0,
            xanchor="left",
        ),
        xaxis=dict(
            title=dict(text=axis_title, standoff=18),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#f0f0f0",
        ),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=-0.48, yanchor="top", font=dict(size=10)),
        showlegend=True,
        uirevision=run.run_id,
        margin=dict(l=10, r=10, t=36, b=48),
    )
    return fig


def _run_metric_name(run: RunData) -> str | None:
    """Resolve the configured texture metric for a run (mse_gpu / flip_gpu / ...)."""
    eval_cfg = run.config.get("evaluation") or {}
    metric = eval_cfg.get("metric")
    if isinstance(metric, str) and metric:
        return metric
    # Fall back to whatever a trial recorded if config didn't carry it.
    for trial in run.trials:
        name = getattr(trial, "metric_name", None)
        if name:
            return name
    return None


def _overview_panel_children(run: RunData) -> list:
    """Key run stats for the top-left overview panel."""
    from loader import extract_objective_dict

    objective_raw = extract_objective_dict(run.config)
    signature = _signature_details(run)
    metric_name = _run_metric_name(run)

    # suite_id lives in summary.json but not on RunData
    suite_id: str | None = None
    try:
        with open(run.run_dir / "summary.json") as _f:
            suite_id = json.load(_f).get("suite_id")
    except Exception:
        pass

    objective_mode = (getattr(run, "objective_mode", None) or "").lower()
    objective_value = (
        "(multi-objective)"
        if objective_mode == "multi"
        else _fmt_objective(objective_raw, None)
    )
    items: list[tuple[str, str]] = [
        ("shader", _fmt_scalar(run.shader_id)),
        ("target", signature["signature"]),
        ("trials", str(len(run.trials))),
        ("best", _fmt_scalar(run.best_trial_id) if run.best_trial_id else "—"),
        ("objective", objective_value),
        ("metric", _metric_short_label(metric_name) or "—"),
        ("optimizer", _optimizer_label(getattr(run, "optimizer", None))),
        (
            "method",
            _method_label(
                getattr(run, "strategy", None), getattr(run, "objective_mode", None)
            ),
        ),
    ]
    constraints_str = _fmt_constraints(run)
    if constraints_str:
        items.append(("constraints", constraints_str))
    run_status = getattr(run, "status", None)
    if run_status:
        items.append(("status", _fmt_status(run_status)))
    if suite_id:
        items.insert(1, ("suite", str(suite_id)))
    if run.experiment:
        items.insert(0, ("experiment", run.experiment))
    if run.name:
        items.insert(0, ("name", run.name))

    rows = []
    for label, value in items:
        rows.append(
            html.Div(
                [
                    html.Span(
                        label,
                        style={
                            "color": C_TEXT_FAINT,
                            "minWidth": "64px",
                            "fontSize": "11px",
                            "flexShrink": "0",
                        },
                    ),
                    html.Span(
                        str(value),
                        style={
                            "fontWeight": "700",
                            "fontSize": "11px",
                            "color": C_TEXT,
                            "wordBreak": "break-all",
                        },
                    ),
                ],
                style={"display": "flex", "gap": "8px", "lineHeight": "1.6"},
            )
        )
    return rows


def _image_comparison_children(
    trial: Any,
    *,
    mode: str | None = None,
    show_stored_exr: bool = False,
) -> list:
    """Reference | Inference | Error column(s) with a radio selector for the error mode.

    ``mode`` ∈ {"abs", "sqr", "flip"}. When None the natural default for the
    trial's metric is used (flip → FLIP, mse → squared). When the trial has a
    stored GPU FLIP EXR and ``show_stored_exr`` is True, the error column is
    split into "CPU FLIP" and "GPU FLIP (stored)" cells.
    """
    if trial is None:
        return [
            html.Div(
                "Select a run to view images",
                style={
                    "color": C_TEXT_FAINT,
                    "fontStyle": "italic",
                    "fontSize": "12px",
                    "padding": "16px",
                    "textAlign": "center",
                },
            )
        ]

    label = trial.wandb_run_name or trial.trial_id
    effective_mode = mode or _default_error_mode_for_trial(trial)
    has_stored_exr = bool(getattr(trial, "error_map_path", None))
    show_stored_exr = (
        bool(show_stored_exr) and has_stored_exr and effective_mode == "flip"
    )

    def _img_col(title: str, src: str | None) -> html.Div:
        return html.Div(
            [
                html.Div(
                    title,
                    style={
                        "fontSize": "10px",
                        "color": C_TEXT_FAINT,
                        "fontWeight": "700",
                        "marginBottom": "4px",
                        "textAlign": "center",
                    },
                ),
                html.Img(
                    src=src,
                    style={
                        "width": "100%",
                        "display": "block",
                        "borderRadius": "3px",
                        "border": f"1px solid {C_BORDER_LIGHT}",
                    },
                )
                if src
                else html.Div(
                    "(not available)",
                    style={
                        "color": C_TEXT_FAINT,
                        "fontSize": "11px",
                        "fontStyle": "italic",
                        "textAlign": "center",
                    },
                ),
            ],
            style={"flex": "1 1 0", "minWidth": "0"},
        )

    ref_src = (
        _encode_image(trial.reference_image_path)
        if trial.reference_image_path
        else None
    )
    inf_src = (
        _encode_image(trial.inference_image_path)
        if trial.inference_image_path
        else None
    )
    err_src = (
        _compute_error_map_image(
            trial.reference_image_path,
            trial.inference_image_path,
            effective_mode,
        )
        if trial.reference_image_path and trial.inference_image_path
        else None
    )

    # Build the error column header: radio for mode + optional checkbox for stored EXR.
    mode_radio = dcc.RadioItems(
        id="detail-error-mode-radio",
        options=[{"label": v, "value": k} for k, v in _ERROR_MODE_LABELS.items()],
        value=effective_mode,
        inline=True,
        inputStyle={"marginRight": "3px", "marginLeft": "8px"},
        labelStyle={"fontSize": "11px", "cursor": "pointer"},
        style={"display": "flex", "alignItems": "center"},
    )

    stored_exr_toggle = (
        dcc.Checklist(
            id="detail-show-stored-exr",
            options=[{"label": " stored GPU EXR", "value": "on"}],
            value=["on"] if show_stored_exr else [],
            inputStyle={"marginRight": "3px"},
            labelStyle={"fontSize": "11px", "cursor": "pointer"},
            style={"marginLeft": "8px"},
        )
        if has_stored_exr and effective_mode == "flip"
        else html.Div(id="detail-show-stored-exr", style={"display": "none"})
    )

    controls = html.Div(
        [
            html.Span("Error map:", style={"fontSize": "11px", "color": C_TEXT_MUTED}),
            mode_radio,
            stored_exr_toggle,
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "flexWrap": "wrap",
            "gap": "4px",
            "marginBottom": "6px",
        },
    )

    error_columns: list[html.Div] = []
    if show_stored_exr:
        stored_src = _render_stored_scalar_exr(trial.error_map_path)
        error_columns.append(_img_col("Error · CPU FLIP", err_src))
        error_columns.append(_img_col("Error · GPU FLIP (stored)", stored_src))
    else:
        error_columns.append(
            _img_col(f"Error · {_ERROR_MODE_LABELS[effective_mode]}", err_src)
        )

    image_row = html.Div(
        [
            _img_col("Reference", ref_src),
            _img_col("Inference", inf_src),
            *error_columns,
        ],
        style={"display": "flex", "gap": "6px"},
    )

    return [
        html.Div(
            label,
            style={
                "fontSize": "10px",
                "color": C_TEXT_MUTED,
                "marginBottom": "4px",
                "paddingLeft": "2px",
            },
        ),
        controls,
        image_row,
    ]


def _run_row(run: RunIndexData) -> dict:
    is_success = (run.status or "").lower() in ("success", "succeeded")
    return {
        "run_path": str(run.run_dir),
        "name": run.name or run.run_id,
        "run_id": run.run_id,
        "shader_id": run.shader_id,
        "target_function": run.target_function,
        "started_at": run.started_at_label,
        "experiment": run.experiment or "—",
        "total_duration_s": _fmt_duration(run.total_duration_s),
        "status": _fmt_status(run.status),
        "error": _fmt_sci(run.error_mean) if is_success else "—",
        "speedup": _fmt_ratio(run.speedup_ratio_mean) if is_success else "—",
        "objective": _objective_cell(run) if is_success else "—",
        "metric": _metric_short_label(run.metric_name) or "—",
        "backend": run.backend,
        "is_local": run.is_local,
    }


def _make_run_table(
    table_id: Any,
    rows: list[dict],
    *,
    experiment_meta: dict[str, dict[str, Any]] | None = None,
) -> dash_table.DataTable:
    tooltip_data: list[dict[str, Any]] = []
    for row in rows:
        cell_tips: dict[str, Any] = {}

        run_id = row.get("run_id")
        if run_id:
            cell_tips["name"] = {"value": f"run-id: `{run_id}`", "type": "markdown"}

        if experiment_meta:
            key = row.get("experiment")
            meta = experiment_meta.get(key) if key and key != "—" else None
            if meta and (meta.get("description") or meta.get("name")):
                header = meta.get("name") or key
                body = f"**{header}**"
                desc = meta.get("description")
                if desc:
                    body += f"\n\n{desc}"
                cell_tips["experiment"] = {"value": body, "type": "markdown"}

        tooltip_data.append(cell_tips)

    return dash_table.DataTable(
        id=table_id,
        columns=[
            {"name": "name", "id": "name"},
            {"name": "shader-id", "id": "shader_id"},
            {"name": "target-function", "id": "target_function"},
            {"name": "date + time", "id": "started_at"},
            {"name": "experiment", "id": "experiment"},
            {"name": "total duration", "id": "total_duration_s"},
            {"name": "status", "id": "status"},
            {"name": "error", "id": "error"},
            {"name": "speedup", "id": "speedup"},
            {"name": "objective", "id": "objective"},
            {"name": "metric", "id": "metric"},
            {"name": "backend", "id": "backend"},
        ],
        tooltip_data=tooltip_data or None,
        tooltip_duration=None,
        data=rows,
        active_cell=None,
        row_selectable="multi",
        selected_rows=[],
        sort_action="custom",
        sort_mode="multi",
        sort_by=[{"column_id": "started_at", "direction": "desc"}],
        style_table={
            "overflowX": "auto",
            "maxHeight": "360px",
            "overflowY": "auto",
        },
        fixed_rows={"headers": True},
        style_header={
            "backgroundColor": "#f1f3f4",
            "fontWeight": "bold",
            "fontSize": "12px",
            "border": "1px solid #ddd",
        },
        style_cell={
            "fontSize": "12px",
            "padding": "4px 6px",
            "border": "1px solid #eee",
            "whiteSpace": "nowrap",
            "cursor": "pointer",
        },
        style_data_conditional=cast(
            Any,
            [
                {
                    "if": {"filter_query": '{status} = "Error"'},
                    "backgroundColor": "#fff5f5",
                    "color": "#7f1d1d",
                },
                {
                    "if": {"filter_query": '{status} = "Succeeded"'},
                    "backgroundColor": "#f7fff7",
                },
                {
                    "if": {"filter_query": '{status} = "Constraint violated"'},
                    "backgroundColor": "#fffbeb",
                    "color": "#92400e",
                },
                {
                    "if": {"filter_query": '{status} = "Remote"'},
                    "backgroundColor": "#f0f9ff",
                    "color": "#0369a1",
                    "fontStyle": "italic",
                },
            ],
        ),
    )


def _suite_summary_text(index: OutputIndexData, suite_id: str) -> str:
    suite = next((item for item in index.suites if item.suite_id == suite_id), None)
    if suite is None:
        return ""
    parts = [
        f"started {suite.started_at.strftime('%Y-%m-%d %H:%M:%S') if suite.started_at else '—'}",
        f"duration {_fmt_duration(suite.duration_s)}",
        f"planned {suite.total_planned_runs}",
        f"executed {suite.total_executed}",
        f"ok {suite.total_succeeded}",
        f"failed {suite.total_failed}",
    ]
    if suite.input_configs:
        parts.append(f"configs: {', '.join(suite.input_configs)}")
    return "  ·  ".join(parts)


def _build_run_sections(index: OutputIndexData) -> list:
    children: list = []

    experiment_meta: dict[str, dict[str, Any]] = {}
    for suite in index.suites:
        for key, meta in (suite.experiments or {}).items():
            if isinstance(meta, dict):
                experiment_meta.setdefault(key, meta)

    standalone_rows = [_run_row(run) for run in index.standalone_runs]
    children.append(
        html.Details(
            [
                html.Summary(
                    f"Standalone runs ({len(standalone_rows)})",
                    style={"fontWeight": "bold", "cursor": "pointer"},
                ),
                html.Div(
                    [
                        html.P(
                            "Runs not attached to a suite summary.",
                            style={"color": "#666", "margin": "8px 0 12px"},
                        ),
                        _make_run_table(
                            {"type": "run-index-table", "suite": "standalone"},
                            standalone_rows,
                            experiment_meta=experiment_meta,
                        ),
                    ]
                    if standalone_rows
                    else [
                        html.P(
                            "No standalone runs found.",
                            style={"color": "#888", "fontStyle": "italic"},
                        )
                    ],
                    style={"padding": "8px 0 0"},
                ),
            ],
            open=bool(standalone_rows),
            style={
                "padding": "10px 12px",
                "marginBottom": "12px",
                "border": "1px solid #ddd",
                "borderRadius": "8px",
                "background": "#fff",
            },
        )
    )

    for suite in index.suites:
        suite_runs = [run for run in index.runs if run.suite_id == suite.suite_id]
        suite_rows = [_run_row(run) for run in suite_runs]
        remote_count = sum(1 for r in suite_runs if not r.is_local)
        suite_download_btn = (
            html.Button(
                f"☁ Download {remote_count} remote run{'s' if remote_count != 1 else ''}",
                id={"type": "download-suite-btn", "suite": suite.suite_id},
                n_clicks=0,
                style={
                    "marginLeft": "10px",
                    "fontSize": "11px",
                    "padding": "2px 8px",
                    "cursor": "pointer",
                    "border": "1px solid #7dd3fc",
                    "borderRadius": "999px",
                    "background": "#e0f2fe",
                    "color": "#0369a1",
                    "fontWeight": "600",
                    "verticalAlign": "middle",
                },
            )
            if _orchestrator is not None and remote_count > 0
            else None
        )
        children.append(
            html.Details(
                [
                    html.Summary(
                        [
                            html.Span(f"{suite.suite_id} ({len(suite_rows)} runs)"),
                            *([suite_download_btn] if suite_download_btn else []),
                        ],
                        style={
                            "fontWeight": "bold",
                            "cursor": "pointer",
                            "display": "flex",
                            "alignItems": "center",
                        },
                    ),
                    html.Div(
                        [
                            html.P(
                                _suite_summary_text(index, suite.suite_id),
                                style={
                                    "color": "#666",
                                    "margin": "8px 0 12px",
                                    "fontSize": "12px",
                                },
                            ),
                            _make_run_table(
                                {"type": "run-index-table", "suite": suite.suite_id},
                                suite_rows,
                                experiment_meta=experiment_meta,
                            ),
                        ]
                        if suite_rows
                        else [
                            html.P(
                                "No matching run summaries were found for this suite.",
                                style={"color": "#888", "fontStyle": "italic"},
                            )
                        ],
                        style={"padding": "8px 0 0"},
                    ),
                ],
                open=False,
                style={
                    "padding": "10px 12px",
                    "marginBottom": "12px",
                    "border": "1px solid #ddd",
                    "borderRadius": "8px",
                    "background": "#fff",
                },
            )
        )

    # Orphaned runs: have a suite_id but the suite manifest isn't available locally.
    # This can happen when runs were downloaded individually without their suite.
    known_suite_ids = {suite.suite_id for suite in index.suites}
    orphaned_rows = [
        _run_row(run)
        for run in index.runs
        if run.suite_id is not None and run.suite_id not in known_suite_ids
    ]
    if orphaned_rows:
        children.append(
            html.Details(
                [
                    html.Summary(
                        f"Detached runs ({len(orphaned_rows)}) — suite not available locally",
                        style={"fontWeight": "bold", "cursor": "pointer"},
                    ),
                    html.Div(
                        [
                            html.P(
                                "These runs reference a suite whose manifest has not been downloaded.",
                                style={"color": "#666", "margin": "8px 0 12px"},
                            ),
                            _make_run_table(
                                {"type": "run-index-table", "suite": "__orphaned__"},
                                orphaned_rows,
                                experiment_meta=experiment_meta,
                            ),
                        ],
                        style={"padding": "8px 0 0"},
                    ),
                ],
                open=True,
                style={
                    "padding": "10px 12px",
                    "marginBottom": "12px",
                    "border": "1px solid #f59e0b",
                    "borderRadius": "8px",
                    "background": "#fffbeb",
                },
            )
        )

    if not index.suites and not standalone_rows and not orphaned_rows:
        children.append(
            html.Div(
                "No runs found in this output directory.",
                style={"color": "#888", "fontStyle": "italic", "padding": "12px"},
            )
        )

    return children


def _remote_run_placeholder(run_path: str) -> list:
    run_id = Path(run_path).name
    download_btn = html.Button(
        "☁ Download & view",
        id="download-run-btn",
        n_clicks=0,
        style={
            **_action_button_style(accent="#e0f2fe"),
            "color": "#0369a1",
            "border": "1px solid #7dd3fc",
        },
    )
    children: list = [
        html.Div(
            [
                html.Span(run_id, style={"fontSize": "22px", "fontWeight": "800"}),
                _remote_badge(),
            ],
            style={"display": "flex", "alignItems": "center", "gap": "10px"},
        ),
        html.Div(
            "This run is stored remotely and has not been downloaded yet.",
            style={"color": "#555", "fontSize": "13px", "marginTop": "6px"},
        ),
    ]
    # Only include the inline download button when the header-actions download
    # button is NOT shown (i.e. no orchestrator configured).
    if _orchestrator is None:
        children.append(
            html.Div(
                [download_btn],
                style={"display": "flex", "gap": "8px", "marginTop": "10px"},
            )
        )
    return children


_BACK_HIDDEN: dict = {
    "display": "none",
    "background": "none",
    "border": "none",
    "fontSize": "20px",
    "cursor": "pointer",
    "color": C_TEXT_SEC,
    "padding": "0 10px 0 0",
    "lineHeight": "1",
    "flexShrink": "0",
}
_BACK_VISIBLE: dict = {
    "display": "inline-flex",
    "alignItems": "center",
    "background": "none",
    "border": "none",
    "fontSize": "20px",
    "cursor": "pointer",
    "color": C_TEXT_SEC,
    "padding": "0 10px 0 0",
    "lineHeight": "1",
    "flexShrink": "0",
}
_HDR_LIST_SHOW: dict = {"display": "flex", "alignItems": "center", "flex": "1"}
_HDR_LIST_HIDE: dict = {"display": "none"}
_HDR_RUN_SHOW: dict = {
    "display": "flex",
    "alignItems": "center",
    "gap": "8px",
    "flex": "1",
    "minWidth": "0",
}
_HDR_RUN_HIDE: dict = {"display": "none"}
_HDR_ACTIONS_SHOW: dict = {
    "display": "flex",
    "alignItems": "center",
    "gap": "6px",
    "flexShrink": "0",
}


def _header_actions_children(run: RunData) -> list:
    """Action buttons placed in the right section of the main header."""
    relative_run_path = _relative_run_path(run.run_dir)
    is_local = (run.run_dir / "summary.json").exists()
    children: list = [
        dcc.Clipboard(
            id="copy-run-path-clipboard",
            content=relative_run_path,
            children="Copy path",
            title="Copy relative run-dir path",
            style=_action_button_style(),
        ),
        html.A(
            "Shadertoy",
            href=f"https://www.shadertoy.com/view/{run.shader_id}",
            target="_blank",
            style=_action_button_style(),
        ),
    ]
    if run.sweep_id and run.wandb_entity and run.wandb_project:
        children.append(
            html.A(
                "W&B sweep ↗",
                href=f"https://wandb.ai/{run.wandb_entity}/{run.wandb_project}/sweeps/{run.sweep_id}",
                target="_blank",
                style=_action_button_style(),
            )
        )
    children.append(
        html.Button(
            "📂",
            id="open-folder-btn",
            n_clicks=0,
            disabled=not is_local,
            type="button",
            title="Open run folder",
            style={**_action_button_style(), "fontSize": "14px", "padding": "4px 8px"},
        )
    )
    return children


def _remote_header_actions() -> list:
    """Download button for the header actions area when a remote run is selected."""
    if _orchestrator is None:
        return []
    return [
        html.Button(
            "☁ Download & view",
            id="download-run-btn",
            n_clicks=0,
            style={
                **_action_button_style(accent="#e0f2fe"),
                "color": "#0369a1",
                "border": "1px solid #7dd3fc",
            },
        ),
        dcc.Loading(
            html.Div(
                id="download-status-msg",
                style={"fontSize": "12px", "color": "#b91c1c"},
            ),
            type="dot",
            color=C_ACCENT,
        ),
    ]


# ───────────────────────────────────────────────────────────────────────────
# Compare view
# ───────────────────────────────────────────────────────────────────────────

# Config keys/prefixes to ignore when computing a config diff for the compare view.
_COMPARE_IGNORE_KEYS = (
    "run_id",
    "name",
    "started_at",
    "output_dir",
    "_meta",
    "optimization.wandb.tags",  # legacy schema
    "logging.wandb.tags",
)


def _run_label(run: RunData) -> str:
    """Display label for a run in compare-view headers, legends, and tooltips.

    Uses the human-readable ``name`` when set on the run, falling back to the
    run-id so legacy runs without ``name`` still render correctly.
    """
    return run.name or run.run_id


def _is_ignored_config_key(key: str) -> bool:
    for p in _COMPARE_IGNORE_KEYS:
        if key == p or key.startswith(p + ".") or key.endswith("." + p):
            return True
    return False


# Key prefixes that should only be compared within a subset of runs (by backend).
# For each prefix, runs whose backend isn't in the allowed set are excluded
# from the equality check; if the remaining values are all identical, the key
# is dropped from the diff entirely.
_BACKEND_SCOPED_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("optimization.model_defaults.", ("mlp",)),  # legacy schema
    ("optimization.lut_defaults.", ("lut",)),  # legacy schema
    ("model.mlp.", ("mlp",)),
    ("model.lut.", ("lut",)),
)

# Prefixes that should be compared *within each backend group separately* — the
# key is included if it differs within at least one group.
_PER_BACKEND_PREFIXES: tuple[str, ...] = (
    "optimization.sweep.parameters.",  # legacy schema
    "hpo.parameters.",
)


def _key_backend_scope(key: str) -> tuple[str, ...] | None:
    """Return the set of backends a key applies to, or None if globally scoped."""
    for prefix, backends in _BACKEND_SCOPED_PREFIXES:
        if key.startswith(prefix):
            return backends
    return None


def _flatten_config(cfg: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into {dot.path: leaf_value}. Lists are kept as leaves."""
    out: dict[str, Any] = {}
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten_config(v, sub))
            else:
                out[sub] = v
    return out


_MISSING = object()


def _hashable(v: Any) -> Any:
    if isinstance(v, list):
        return ("__list__",) + tuple(_hashable(x) for x in v)
    if isinstance(v, dict):
        return ("__dict__",) + tuple(sorted((k, _hashable(vv)) for k, vv in v.items()))
    if v is _MISSING:
        return ("__missing__",)
    return v


def _diff_run_configs(runs: list[RunData]) -> list[tuple[str, list[Any]]]:
    """Return [(key, [values_per_run])] for keys whose values differ across runs.

    Special scoping:
    * Keys under ``optimization.model_defaults.*`` are only meaningful for mlp
      runs; we drop them unless they differ within the mlp subset.
      ``optimization.lut_defaults.*`` is symmetric for lut runs.
    * Keys under ``optimization.sweep.parameters.*`` are compared within each
      backend group separately — included if they differ within any group.
    """
    flats = [_flatten_config(r.config) for r in runs]
    backends = [(r.backend or "").lower() for r in runs]
    keys: set[str] = set()
    for f in flats:
        keys.update(f.keys())

    differing: list[tuple[str, list[Any]]] = []
    for key in sorted(keys):
        if _is_ignored_config_key(key):
            continue

        values = [f.get(key, _MISSING) for f in flats]

        # Per-backend split (sweep.parameters): include if differs within any group.
        if any(key.startswith(p) for p in _PER_BACKEND_PREFIXES):
            unique_backends = {b for b in backends if b}
            include = False
            for b in unique_backends:
                group = [v for v, rb in zip(values, backends) if rb == b]
                if len({_hashable(v) for v in group}) > 1:
                    include = True
                    break
            if include:
                differing.append((key, values))
            continue

        # Single-backend scope (model_defaults / lut_defaults): compare only
        # within that backend subset.
        scope = _key_backend_scope(key)
        if scope is not None:
            scoped_values = [v for v, rb in zip(values, backends) if rb in scope]
            if not scoped_values:
                continue
            if len({_hashable(v) for v in scoped_values}) > 1:
                differing.append((key, values))
            continue

        # Default: global comparison.
        if len({_hashable(v) for v in values}) > 1:
            differing.append((key, values))
    return differing


def _fmt_config_diff_value(v: Any) -> str:
    if v is _MISSING:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt_config_diff_value(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:g}"
    if v is None:
        return "null"
    return str(v)


def _best_trial_of(run: RunData) -> Any:
    """Each run's own best trial (by its own objective), per user spec."""
    bt = next((t for t in run.trials if t.trial_id == run.best_trial_id), None)
    if bt is None and run.trials:
        bt = run.trials[0]
    return bt


def _references_match(runs: list[RunData]) -> tuple[bool, list[str]]:
    """Compare each run's reference image pixel-wise against run[0].

    Comparison is done in linear light so mixed EXR/PNG runs are comparable.
    Threshold: max abs diff > 1/255 (≈ one 8-bit step) in linear space.
    """
    import numpy as np

    from sweep_dashboard import _load_image_linear

    refs: list[tuple[str, Any]] = []
    for r in runs:
        bt = _best_trial_of(r)
        if bt is None or not bt.reference_image_path:
            return False, [r.run_id]
        try:
            arr = _load_image_linear(bt.reference_image_path)
        except Exception:
            return False, [r.run_id]
        refs.append((r.run_id, arr))

    _, base = refs[0]
    differing: list[str] = []
    threshold = 1.0 / 255.0
    for rid, arr in refs[1:]:
        if arr.shape != base.shape:
            differing.append(rid)
            continue
        max_diff = float(np.max(np.abs(arr - base)))
        if max_diff > threshold:
            differing.append(rid)
    return (len(differing) == 0), differing


def _compare_error_block(title: str, detail: str = "") -> html.Div:
    return html.Div(
        [
            html.Div(title, style={"fontWeight": "700", "fontSize": "14px"}),
            *(
                [html.Div(detail, style={"marginTop": "6px", "fontSize": "12px"})]
                if detail
                else []
            ),
        ],
        style={
            "padding": "16px 20px",
            "margin": "16px",
            "border": "1px solid #fca5a5",
            "borderRadius": "8px",
            "background": "#fef2f2",
            "color": "#7f1d1d",
        },
    )


def _compare_run_color(idx: int) -> str:
    # COLORS comes from sweep_dashboard (re-exported via import).
    from sweep_dashboard import COLORS  # noqa: E402

    return COLORS[idx % len(COLORS)]


def _run_color_chip(color: str) -> html.Span:
    return html.Span(
        "",
        style={
            "display": "inline-block",
            "width": "10px",
            "height": "10px",
            "borderRadius": "50%",
            "background": color,
            "marginRight": "6px",
            "verticalAlign": "middle",
        },
    )


# Shared grid template & helpers — used by config diff, metric grid, and image grid
# to keep their N+1 columns visually aligned.
_COMPARE_GRID_GAP = "8px"


def _compare_grid_columns(n_runs: int) -> str:
    return f"repeat({n_runs + 1}, minmax(0, 1fr))"


def _compare_grid_row(children: list, *, margin_bottom: str = "6px") -> html.Div:
    return html.Div(
        children,
        style={
            "display": "grid",
            "gridTemplateColumns": _compare_grid_columns(
                len(children) - 1 if children else 0
            ),
            "gap": _COMPARE_GRID_GAP,
            "marginBottom": margin_bottom,
        },
    )


def _compare_label_cell(text: str) -> html.Div:
    return html.Div(
        text,
        style={
            "fontSize": "11px",
            "color": C_TEXT_FAINT,
            "fontWeight": "700",
            "padding": "6px 4px",
            "display": "flex",
            "alignItems": "center",
        },
    )


def _compare_config_diff_table(runs: list[RunData]) -> html.Div:
    diffs = _diff_run_configs(runs)
    n = len(runs)

    # Header row: "key" + per-run id with color chip.
    header_cells = [_compare_label_cell("key")]
    for i, r in enumerate(runs):
        header_cells.append(
            html.Div(
                [_run_color_chip(_compare_run_color(i)), _run_label(r)],
                style={
                    "fontSize": "11px",
                    "color": C_TEXT_SEC,
                    "fontWeight": "700",
                    "padding": "6px 4px",
                    "borderBottom": f"1px solid {C_BORDER}",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                    "whiteSpace": "nowrap",
                },
            )
        )

    rows: list[html.Div] = [_compare_grid_row(header_cells, margin_bottom="4px")]

    if not diffs:
        rows.append(
            html.Div(
                "All compared run configs are identical (after ignoring metadata).",
                style={
                    "color": C_TEXT_FAINT,
                    "fontStyle": "italic",
                    "fontSize": "11px",
                    "padding": "6px 4px",
                    "gridColumn": f"1 / span {n + 1}",
                },
            )
        )
        return html.Div(rows)

    for key, values in diffs:
        cells = [
            html.Div(
                key,
                style={
                    "fontSize": "11px",
                    "color": "#374151",
                    "padding": "3px 4px",
                    "borderBottom": f"1px solid #f1f5f9",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                    "whiteSpace": "nowrap",
                },
            )
        ]
        for v in values:
            cells.append(
                html.Div(
                    _fmt_config_diff_value(v),
                    style={
                        "fontSize": "11px",
                        "color": C_TEXT,
                        "fontWeight": "600",
                        "padding": "3px 4px",
                        "borderBottom": f"1px solid #f1f5f9",
                        "overflow": "hidden",
                        "textOverflow": "ellipsis",
                        "whiteSpace": "nowrap",
                    },
                )
            )
        rows.append(_compare_grid_row(cells, margin_bottom="0"))

    return html.Div(rows)


def _fmt_freq_count(v: Any) -> str:
    """`frequency_encoding_freqs == 0` means disabled — render as em-dash."""
    if v in (0, "0", None):
        return "—"
    if isinstance(v, (list, tuple)):
        return str(len(v)) if v else "—"
    return _fmt_scalar(v)


def _compare_metric_grid_children(
    runs: list[RunData], selected_idx: int | None = None
) -> list:
    """Grid of per-run metrics (best trial). Click a cell to highlight that run.

    Always shows Speedup and Error rows. Additionally shows backend-specific
    rows when at least one compared run uses that backend:
    * mlp → hidden width, hidden layers, number of frequencies
    * lut → resolution, sampling
    Cells for runs whose backend doesn't apply render as ``—`` and remain
    clickable.
    """
    backends = [(r.backend or "").lower() for r in runs]
    has_mlp = any(b == "mlp" for b in backends)
    has_lut = any(b == "lut" for b in backends)

    def _cell(i: int, text: str, metric: str) -> html.Button:
        color = _compare_run_color(i)
        is_sel = selected_idx == i
        return html.Button(
            text,
            id={"type": "compare-run-cell", "idx": i, "metric": metric},
            n_clicks=0,
            style={
                "padding": "6px 8px",
                "border": f"1px solid {C_BORDER_LIGHT}",
                "borderLeft": f"{'6px' if is_sel else '4px'} solid {color}",
                "borderRadius": "4px",
                "background": "#eff6ff" if is_sel else C_BG_WHITE,
                "fontSize": "12px",
                "fontWeight": "700",
                "color": C_TEXT,
                "cursor": "pointer",
                "textAlign": "center",
                "width": "100%",
                "boxShadow": ("0 0 0 2px #93c5fd" if is_sel else "none"),
            },
        )

    def _row(label: str, metric: str, value_fn: Any) -> html.Div:
        cells: list = [_compare_label_cell(label)]
        for i, r in enumerate(runs):
            cells.append(_cell(i, value_fn(r), metric))
        return _compare_grid_row(cells, margin_bottom="6px")

    def _best_speedup(r: RunData) -> str:
        bt = _best_trial_of(r)
        return _fmt_ratio(bt.speedup_ratio) if bt else "—"

    def _best_error(r: RunData) -> str:
        bt = _best_trial_of(r)
        return _fmt_sci(bt.error_mean) if bt else "—"

    def _best_hparam(
        backend: str, model_key: str, defaults_key: str, field: str, fmt: Any
    ):
        """Return the best trial's value for ``field`` — hparams override defaults."""

        def _read(r: RunData) -> str:
            if (r.backend or "").lower() != backend:
                return "—"
            bt = _best_trial_of(r)
            if bt is not None and field in bt.hparams:
                return fmt(bt.hparams.get(field))
            # New schema: model.<model_key>; legacy: optimization.<defaults_key>.
            model_section = r.config.get("model") or {}
            defaults = (
                model_section.get(model_key)
                or (r.config.get("optimization") or {}).get(defaults_key)
                or {}
            )
            return fmt(defaults.get(field))

        return _read

    def _model_default(field: str, *, fmt: Any = _fmt_scalar):
        return _best_hparam("mlp", "mlp", "model_defaults", field, fmt)

    def _lut_default(field: str, *, fmt: Any = _fmt_scalar):
        return _best_hparam("lut", "lut", "lut_defaults", field, fmt)

    rows: list[html.Div] = [
        _row("speedup", "speedup", _best_speedup),
        _row("error", "error", _best_error),
    ]

    if has_mlp:
        rows.append(
            _row("Hidden width", "hidden_width", _model_default("hidden_width"))
        )
        rows.append(
            _row("Hidden layers", "hidden_layers", _model_default("hidden_layers"))
        )
        rows.append(
            _row(
                "Num frequencies",
                "freq_count",
                _model_default("frequency_encoding_freqs", fmt=_fmt_freq_count),
            )
        )

    if has_lut:
        rows.append(_row("Resolution", "resolution", _lut_default("resolution")))
        rows.append(_row("Sampling", "sampling", _lut_default("sampling")))

    # Drop trailing margin on the very last row.
    if rows:
        last = rows[-1]
        last.style = {**(last.style or {}), "marginBottom": "0"}

    return rows


def _compare_image_grid(runs: list[RunData], *, mode: str = "flip") -> Any:
    ok, differing = _references_match(runs)
    if not ok:
        return _compare_error_block(
            "Reference images differ between runs — cannot show image comparison.",
            "Runs that diverge from the first run's reference: " + ", ".join(differing),
        )
    if mode not in _ERROR_MODE_LABELS:
        mode = "flip"

    def _img_cell(src: str | None, *, placeholder: str = "—") -> Any:
        if src is None:
            return html.Div(
                placeholder,
                style={
                    "color": C_TEXT_FAINT,
                    "fontStyle": "italic",
                    "fontSize": "11px",
                    "textAlign": "center",
                    "padding": "24px 0",
                },
            )
        return html.Img(
            src=src,
            style={
                "width": "100%",
                "display": "block",
                "borderRadius": "3px",
                "border": f"1px solid {C_BORDER_LIGHT}",
            },
        )

    # Row 1: reference (run 0), then inference image per run.
    base_bt = _best_trial_of(runs[0])
    ref_src = (
        _encode_image(base_bt.reference_image_path)
        if (base_bt and base_bt.reference_image_path)
        else None
    )

    inf_cells = [_img_cell(ref_src)]
    err_cells = [_compare_label_cell(f"Error · {_ERROR_MODE_LABELS[mode]}")]

    for r in runs:
        bt = _best_trial_of(r)
        inf_src = (
            _encode_image(bt.inference_image_path)
            if (bt and bt.inference_image_path)
            else None
        )
        err_src = None
        if bt and bt.reference_image_path and bt.inference_image_path:
            err_src = _compute_error_map_image(
                bt.reference_image_path, bt.inference_image_path, mode
            )
        inf_cells.append(_img_cell(inf_src))
        err_cells.append(_img_cell(err_src))

    # Reference label aligned with the first column.
    ref_label = [_compare_label_cell("Reference / inference")]
    ref_label += [html.Div() for _ in runs]  # filler cells to keep grid alignment

    return html.Div(
        [
            _compare_grid_row(ref_label, margin_bottom="4px"),
            _compare_grid_row(inf_cells, margin_bottom="6px"),
            _compare_grid_row(err_cells, margin_bottom="0"),
        ]
    )


def _eval_intervals(runs: list[RunData]) -> list[tuple[Any, Any] | None]:
    out: list[tuple[Any, Any] | None] = []
    for r in runs:
        traj = ((r.config.get("evaluation") or {}).get("trajectory") or {}).get(
            "time_interval"
        )
        if isinstance(traj, (list, tuple)) and len(traj) == 2:
            out.append((traj[0], traj[1]))
        else:
            out.append(None)
    return out


def _make_compare_eval_figure(
    runs: list[RunData], selected_idx: int | None = None
) -> go.Figure:
    """Correctness + perf of each run's best trial, colored by run. Dims non-selected."""
    from plotly.subplots import make_subplots as _msp
    from sweep_dashboard import _rgba  # noqa: E402

    # Interval consistency check moves here so the figure component stays stable.
    intervals = _eval_intervals(runs)
    interval_keys = {tuple(iv) if iv is not None else None for iv in intervals}
    if len(interval_keys) > 1:
        interval_detail = "; ".join(
            f"{_run_label(r)}: {iv}" for r, iv in zip(runs, intervals)
        )
        return _placeholder_figure(
            "Evaluation intervals differ — cannot plot correctness / performance."
            f"<br><span style='font-size:11px'>{interval_detail}</span>"
        )

    fig = _msp(
        rows=2,
        cols=2,
        subplot_titles=[
            "Inference time (ms)",
            "Reference render time (ms)",
            "Correctness error",
            "",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    for idx, r in enumerate(runs):
        color = _compare_run_color(idx)
        bt = _best_trial_of(r)
        if bt is None:
            continue
        is_selected = selected_idx is None or selected_idx == idx
        line_opacity = 1.0 if is_selected else 0.12
        band_alpha = 0.15 if is_selected else 0.03
        ph = bt.performance_history
        if ph:
            steps = [h["perf/step"] for h in ph]
            for row, col, mean_k, min_k, max_k in [
                (
                    1,
                    1,
                    "perf/inference/mean_ms",
                    "perf/inference/min_ms",
                    "perf/inference/max_ms",
                ),
                (
                    1,
                    2,
                    "perf/reference/mean_ms",
                    "perf/reference/min_ms",
                    "perf/reference/max_ms",
                ),
            ]:
                mean_v = [h[mean_k] for h in ph]
                min_v = [h[min_k] for h in ph]
                max_v = [h[max_k] for h in ph]
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=min_v,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=r.run_id,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=max_v,
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=_rgba(color, band_alpha),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=r.run_id,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=mean_v,
                        mode="lines",
                        name=_run_label(r),
                        line=dict(color=color, width=2),
                        opacity=line_opacity,
                        legendgroup=r.run_id,
                        showlegend=(row == 1 and col == 1),
                        hovertemplate=f"{_run_label(r)}<br>step=%{{x}}<br>%{{y:.4f}} ms<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
        ch = bt.correctness_history
        if ch:
            steps = [h["correctness/step"] for h in ch]
            # New entries use "correctness/error"; legacy used "correctness/mse".
            errors = [h.get("correctness/error", h.get("correctness/mse")) for h in ch]
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=errors,
                    mode="lines",
                    name=_run_label(r),
                    line=dict(color=color, width=2),
                    opacity=line_opacity,
                    legendgroup=r.run_id,
                    showlegend=False,
                    hovertemplate=f"{_run_label(r)}<br>step=%{{x}}<br>error=%{{y:.3e}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

    _ax = dict(
        showline=True,
        linewidth=1,
        linecolor="#d1d5db",
        mirror=True,
        showgrid=True,
        gridcolor="#f0f0f0",
    )
    fig.update_yaxes(title_text="ms", row=1, col=1, **_ax)
    fig.update_yaxes(title_text="ms", row=1, col=2, **_ax)
    fig.update_yaxes(title_text="Error", type="log", row=2, col=1, **_ax)
    fig.update_xaxes(title_text="Trajectory step", row=2, col=1, **_ax)
    fig.update_xaxes(title_text="Trajectory step", row=2, col=2, **_ax)
    fig.update_xaxes(row=1, col=1, **_ax)
    fig.update_xaxes(row=1, col=2, **_ax)
    fig.update_yaxes(row=2, col=2, **_ax)
    fig.update_layout(
        height=560,
        showlegend=True,
        legend=dict(orientation="h", y=-0.08),
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=50),
    )
    return fig


def _make_compare_pareto_figure(
    runs: list[RunData], selected_idx: int | None = None
) -> go.Figure:
    """Pareto plot across all trials of all runs; color by run; star = each run's best.

    Non-selected runs are dimmed (opacity 0.2) when a selection is active.
    """
    fig = go.Figure()

    all_points: list[tuple[float, float]] = []
    y_values: list[float] = []

    x_values: list[float] = []
    for idx, r in enumerate(runs):
        color = _compare_run_color(idx)
        is_selected = selected_idx is None or selected_idx == idx
        circle_opacity = 0.6 if is_selected else 0.2
        star_opacity = 1.0 if is_selected else 0.2
        valid_trials = [
            t
            for t in r.trials
            if t.error_mean is not None and t.speedup_ratio is not None
        ]
        if not valid_trials:
            continue
        best_id = r.best_trial_id
        feasible = [t for t in valid_trials if t.status != "constraint_violated"]
        violated = [t for t in valid_trials if t.status == "constraint_violated"]

        # Star the full Pareto frontier for MOBO runs (pareto_trial_ids populated
        # only for multi-objective); single-objective falls back to the one best.
        pareto_ids = set(getattr(r, "pareto_trial_ids", []) or [])
        star_ids = pareto_ids if pareto_ids else ({best_id} if best_id else set())

        # Feasible, non-starred → circles.
        circle_trials = [t for t in feasible if t.trial_id not in star_ids]
        if circle_trials:
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in circle_trials],
                    y=[t.speedup_ratio for t in circle_trials],
                    mode="markers",
                    marker=dict(symbol="circle", size=9, color=color),
                    opacity=circle_opacity,
                    name=_run_label(r),
                    legendgroup=r.run_id,
                    hovertext=[
                        f"{_run_label(r)} · {t.trial_id}<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×"
                        for t in circle_trials
                    ],
                    hoverinfo="text",
                    showlegend=True,
                )
            )
        # Constraint-violated → x markers (dimmed).
        if violated:
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in violated],
                    y=[t.speedup_ratio for t in violated],
                    mode="markers",
                    marker=dict(symbol="x", size=9, color=color),
                    opacity=circle_opacity * 0.6,
                    name=_run_label(r) + " (violated)",
                    legendgroup=r.run_id,
                    showlegend=not circle_trials,
                    hovertext=[
                        f"{_run_label(r)} · {t.trial_id}<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×<br><b>constraint violated</b>"
                        for t in violated
                    ],
                    hoverinfo="text",
                )
            )
        # Pareto-optimal (feasible) → stars. For MOBO this is the whole frontier;
        # for single-objective it's just the best trial.
        star_trials = [t for t in feasible if t.trial_id in star_ids]
        if star_trials:
            is_frontier = bool(pareto_ids)
            star_suffix = " (pareto)" if is_frontier else " (best)"
            point_note = "Pareto-optimal" if is_frontier else "best"
            fig.add_trace(
                go.Scatter(
                    x=[t.error_mean for t in star_trials],
                    y=[t.speedup_ratio for t in star_trials],
                    mode="markers",
                    marker=dict(
                        symbol="star",
                        size=20,
                        color=color,
                        line=dict(color="gold", width=2),
                    ),
                    opacity=star_opacity,
                    name=_run_label(r) + star_suffix,
                    legendgroup=r.run_id,
                    showlegend=not circle_trials,  # avoid duplicate legend
                    hovertext=[
                        f"{_run_label(r)} · {point_note} {t.trial_id}"
                        f"<br>error={t.error_mean:.3e}"
                        f"<br>speedup={t.speedup_ratio:.3f}×"
                        for t in star_trials
                    ],
                    hoverinfo="text",
                )
            )
        for t in valid_trials:
            y_values.append(t.speedup_ratio)
            x_values.append(t.error_mean)
        # Frontier is over feasible points only.
        for t in feasible:
            all_points.append((t.error_mean, t.speedup_ratio))

    if not x_values:
        fig.add_annotation(
            text="No error / speedup data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )
        fig.update_layout(
            template="plotly_white", height=520, margin=dict(l=60, r=20, t=40, b=40)
        )
        return fig

    y_min = min(y_values)
    y_max = max(y_values)
    y_span = y_max - y_min
    y_pad = max(y_span * 0.05, y_max * 0.03, 0.05)
    y_lower = max(y_min - y_pad, 0.0)
    y_upper = y_max + y_pad

    # Faint grey 1× reference line.
    fig.add_hline(y=1.0, line_width=1.0, line_dash="dot", line_color="#cbd5e1")

    # Constraint regions: only when every compared run shares them (common in a
    # suite). Otherwise we keep the per-trial × markers but skip the shading.
    shared = _shared_constraints(runs)
    if shared is not None and any(v is not None for v in shared.values()):
        score_obj = None
        if shared.get("score_min") is not None and all(
            (getattr(r, "objective_mode", None) or "").lower() != "multi" for r in runs
        ):
            score_obj = _score_objective_for_run(runs[0])
        _add_constraint_shapes(
            fig,
            speedup_min=shared.get("speedup_min"),
            error_max=shared.get("error_max"),
            score_min=shared.get("score_min"),
            score_objective=score_obj,
            x_min=min(x_values) * 0.8,
            x_max=max(x_values) * 1.25,
            y_lower=y_lower,
            y_upper=y_upper,
        )

    # Pareto frontier across union of feasible points (min error, max speedup).
    sorted_pts = sorted(all_points, key=lambda p: p[0])
    pareto_x: list[float] = []
    pareto_y: list[float] = []
    max_s = float("-inf")
    for mse, sp in sorted_pts:
        if sp >= max_s:
            pareto_x.append(mse)
            pareto_y.append(sp)
            max_s = sp
    if len(pareto_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=pareto_x,
                y=pareto_y,
                mode="lines",
                line=dict(color="black", width=1.5, dash="dot"),
                name="Pareto front",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    _ax = dict(
        showline=True,
        linewidth=1,
        linecolor="#d1d5db",
        mirror=True,
        showgrid=True,
        gridcolor="#f0f0f0",
    )
    fig.update_layout(
        xaxis={**_ax, "title": "Error", "type": "log"},
        yaxis={**_ax, "title": "Speedup ratio", "range": [y_lower, y_upper]},
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=520,
        margin=dict(l=50, r=10, t=30, b=60),
    )
    return fig


def _build_compare_view(run_paths: list[str]) -> list:
    """Build the full content of the compare view div."""
    # Validate locality.
    remote = [p for p in run_paths if not (Path(p) / "summary.json").exists()]
    if remote:
        return [
            _compare_error_block(
                "Cannot compare remote runs — download them first.",
                "Remote: " + ", ".join(Path(p).name for p in remote),
            )
        ]

    runs = [_get_run(p) for p in run_paths]

    # Validate same shader + target_function.
    shader_target = {(r.shader_id, r.target_function) for r in runs}
    if len(shader_target) > 1:
        detail = "; ".join(
            f"{_run_label(r)}: ({r.shader_id}, {r.target_function})" for r in runs
        )
        return [
            _compare_error_block(
                "Cannot compare runs with different shaders or target functions.",
                detail,
            )
        ]

    # Objective consistency check — pareto still renders, but with a warning note.
    from loader import extract_objective_dict

    objectives = []
    for r in runs:
        obj = extract_objective_dict(r.config) or {}
        objectives.append((obj.get("name"), obj.get("k")))
    objectives_consistent = len(set(objectives)) <= 1

    section_style: dict = {
        "padding": "12px 16px",
        "borderBottom": f"1px solid {C_BORDER}",
        "background": C_BG_WHITE,
    }

    config_section = html.Div(
        [
            html.Div(
                "Config diff",
                style={
                    "fontWeight": "700",
                    "fontSize": "13px",
                    "marginBottom": "8px",
                },
            ),
            _compare_config_diff_table(runs),
        ],
        style=section_style,
    )

    metrics_section = html.Div(
        [
            html.Div(
                [
                    html.Span(
                        "Per-run metrics (best trial)",
                        style={"fontWeight": "700", "fontSize": "13px"},
                    ),
                    html.Button(
                        "Clear",
                        id={"type": "compare-clear-btn", "idx": 0},
                        n_clicks=0,
                        style={
                            "marginLeft": "12px",
                            "fontSize": "11px",
                            "padding": "1px 8px",
                            "cursor": "pointer",
                            "border": f"1px solid {C_BORDER}",
                            "borderRadius": "4px",
                            "background": C_BG_WHITE,
                            "verticalAlign": "middle",
                        },
                    ),
                ],
                style={"marginBottom": "8px"},
            ),
            html.Div(
                id="compare-metric-grid",
                children=_compare_metric_grid_children(runs, None),
            ),
        ],
        style=section_style,
    )

    image_section = html.Div(
        [
            html.Div(
                [
                    html.Span(
                        "Images (reference + each run's best trial)",
                        style={"fontWeight": "700", "fontSize": "13px"},
                    ),
                    html.Span(
                        "  ·  Error map:",
                        style={
                            "fontSize": "11px",
                            "color": C_TEXT_MUTED,
                            "marginLeft": "10px",
                        },
                    ),
                    dcc.RadioItems(
                        id="compare-error-mode-radio",
                        options=[
                            {"label": v, "value": k}
                            for k, v in _ERROR_MODE_LABELS.items()
                        ],
                        value="flip",
                        inline=True,
                        inputStyle={"marginRight": "3px", "marginLeft": "8px"},
                        labelStyle={"fontSize": "11px", "cursor": "pointer"},
                        style={"display": "inline-flex", "alignItems": "center"},
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "marginBottom": "8px",
                },
            ),
            html.Div(
                id="compare-image-grid", children=_compare_image_grid(runs, mode="flip")
            ),
        ],
        style=section_style,
    )

    eval_tab_children = [
        dcc.Graph(
            id="compare-eval-chart",
            figure=_make_compare_eval_figure(runs, None),
            config={"displayModeBar": True},
        )
    ]

    pareto_tab_children: list = []
    if not objectives_consistent:
        obj_detail = "; ".join(
            f"{_run_label(r)}: {obj}" for r, obj in zip(runs, objectives)
        )
        pareto_tab_children.append(
            html.Div(
                "Objectives differ across runs — the 'best' marker per run uses each run's own objective. "
                + obj_detail,
                style={
                    "fontSize": "11px",
                    "fontStyle": "italic",
                    "color": C_TEXT_MUTED,
                    "padding": "6px 12px",
                    "background": "#fffbeb",
                    "border": "1px solid #fde68a",
                    "borderRadius": "6px",
                    "margin": "8px 12px 0",
                },
            )
        )
    pareto_tab_children.append(
        dcc.Graph(
            id="compare-pareto-chart",
            figure=_make_compare_pareto_figure(runs, None),
            config={"displayModeBar": True},
        )
    )

    plots_section = html.Div(
        [
            html.Div(
                "Plots",
                style={
                    "fontWeight": "700",
                    "fontSize": "13px",
                    "padding": "8px 16px",
                },
            ),
            dcc.Tabs(
                [
                    dcc.Tab(label="Evaluation", children=eval_tab_children),
                    dcc.Tab(label="Pareto", children=pareto_tab_children),
                ],
                vertical=True,
                style={"height": "100%"},
            ),
        ]
    )

    return [config_section, metrics_section, image_section, plots_section]


def _detail_layout(run_path: str | None):
    """Return 20-tuple consumed by render_selected_run callback.

    The last element is the Objective tab's ``style`` — ``{"display": "none"}``
    hides the tab for multi-objective runs (the graph stays mounted so its
    callback outputs remain valid).
    """
    _ph = _placeholder_figure
    if not run_path:
        return (
            {"display": "block"},  # run-index-view.style
            {"display": "none"},  # run-detail-view.style
            _BACK_HIDDEN,  # back-btn.style
            _HDR_LIST_SHOW,  # header-list-info.style
            _HDR_RUN_HIDE,  # header-run-info.style
            [],  # header-run-info.children
            [],  # header-actions.children
            [],  # detail-overview-panel.children
            _image_comparison_children(None),  # detail-image-comparison.children
            _ph("Select a run to inspect it here"),  # detail-perf-histogram.figure
            [],  # detail-config-panel.children
            [],  # detail-trial-table.columns
            [],  # detail-trial-table.data
            [],  # detail-trial-table.style_data_conditional
            _ph("Select a run to inspect it here"),  # detail-eval-chart.figure
            _ph("Select a run to inspect it here"),  # detail-training-chart.figure
            _ph("Select a run to inspect it here"),  # detail-pareto-chart.figure
            _ph("Select a run to inspect it here"),  # detail-objective-chart.figure
            _ph("Select a run to inspect it here"),  # detail-duration-chart.figure
            {},  # detail-training-tab.style
            {},  # detail-objective-tab.style
            {},  # detail-duration-tab.style
            {"display": "none"},  # detail-duration-fine-container.style
            _ph(""),  # detail-duration-fine-sum.figure
            _ph(""),  # detail-duration-fine-best.figure
        )

    run_id = Path(run_path).name

    # Remote-only run — summary.json not present locally yet.
    if not (Path(run_path) / "summary.json").exists():
        return (
            {"display": "none"},
            {"display": "block"},
            _BACK_VISIBLE,
            _HDR_LIST_HIDE,
            _HDR_RUN_SHOW,
            [
                html.Span(run_id, style={"fontWeight": "800", "fontSize": "15px"}),
                _remote_badge(),
            ],
            _remote_header_actions(),
            [html.Div(_remote_run_placeholder(run_path), style={"padding": "16px"})],
            [],  # image comparison empty for remote runs
            _ph("Download run to inspect it"),
            [],
            [],
            [],
            [],
            _ph("Download run to inspect it"),
            _ph("Download run to inspect it"),
            _ph("Download run to inspect it"),
            _ph("Download run to inspect it"),
            _ph("Download run to inspect it"),
            {},  # detail-training-tab.style
            {},  # detail-objective-tab.style
            {},  # detail-duration-tab.style
            {"display": "none"},  # detail-duration-fine-container.style
            _ph(""),  # detail-duration-fine-sum.figure
            _ph(""),  # detail-duration-fine-best.figure
        )

    run = _get_run(run_path)
    columns, rows, base_styles = _build_table(run)
    styles = _styles_with_selection(base_styles, None)
    best_trial = next((t for t in run.trials if t.trial_id == run.best_trial_id), None)
    if best_trial is None and run.trials:
        best_trial = run.trials[0]

    # Duration tab visibility is gated on the run's CPU profiling level: hidden
    # when off, the top-level breakdown only on coarse, plus the two per-region
    # training breakdowns on fine.
    cpu_level = _cpu_profile_level(run)
    duration_tab_style = {"display": "none"} if cpu_level == "off" else {}
    # Hide the Training tab for backends that don't train (LUT, PySR): when no
    # trial carries any training history there is no loss curve to show.
    has_training = any(
        getattr(t, "training_history", None) is not None for t in run.trials
    )
    training_tab_style = {} if has_training else {"display": "none"}
    fine_container_style = {} if cpu_level == "fine" else {"display": "none"}
    fine_sum_fig = (
        _make_training_cpu_breakdown_figure(run, scope="sum")
        if cpu_level == "fine"
        else _ph("")
    )
    fine_best_fig = (
        _make_training_cpu_breakdown_figure(run, scope="best")
        if cpu_level == "fine"
        else _ph("")
    )
    return (
        {"display": "none"},
        {"display": "block"},
        _BACK_VISIBLE,
        _HDR_LIST_HIDE,
        _HDR_RUN_SHOW,
        [
            html.Span(run.run_id, style={"fontWeight": "800", "fontSize": "15px"}),
            _backend_badge(run.backend),
        ],
        _header_actions_children(run),
        _overview_panel_children(run),
        _image_comparison_children(best_trial),
        _make_perf_histogram(run, run.best_trial_id),
        _config_sections(run),
        columns,
        rows,
        styles,
        _make_eval_figure(run, None),
        _make_training_figure(run, None),
        _make_pareto_figure(run, None),
        _make_objective_figure(run, None),
        _make_duration_breakdown_figure(run),
        training_tab_style,  # detail-training-tab.style
        {"display": "none"}
        if (getattr(run, "objective_mode", None) or "").lower() == "multi"
        else {},  # detail-objective-tab.style
        duration_tab_style,  # detail-duration-tab.style
        fine_container_style,  # detail-duration-fine-container.style
        fine_sum_fig,  # detail-duration-fine-sum.figure
        fine_best_fig,  # detail-duration-fine-best.figure
    )


def build_app(
    output_dir: Path,
    initial_run_dir: Path | None = None,
    orchestrator: Any = None,
) -> Dash:
    global _orchestrator
    _orchestrator = orchestrator
    index = load_output_index(output_dir, orchestrator=orchestrator)
    initial_run_path = str(initial_run_dir) if initial_run_dir is not None else None

    _ph = _placeholder_figure

    app = Dash(__name__, title="Output run browser", suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            dcc.Store(id="selected-run-store", data=initial_run_path),
            dcc.Store(id="detail-selection-store", data=None),
            dcc.Store(id="detail-action-store", data=None),
            dcc.Store(id="download-complete-store", data=0),
            dcc.Store(id="selected-runs-store", data=[]),
            dcc.Store(
                id="view-mode-store",
                data=("detail" if initial_run_path else "list"),
            ),
            dcc.Store(id="compare-selection-store", data=None),
            # Error-map UI state. The "auto" sentinel asks the renderer to pick
            # the natural default for the active trial's metric.
            dcc.Store(id="detail-error-mode-store", data="auto"),
            dcc.Store(id="detail-show-stored-exr-store", data=False),
            dcc.Store(id="compare-error-mode-store", data="flip"),
            dcc.Store(
                id="video-render-store",
                data={
                    "status": "idle",
                    "run_path": None,
                    "trial_id": None,
                    "video_path": None,
                },
            ),
            # ── Global header ──────────────────────────────────────────────
            html.Div(
                [
                    html.Button(
                        "←",
                        id="back-btn",
                        n_clicks=0,
                        title="Back to run list",
                        style=_BACK_HIDDEN,
                    ),
                    # List view title (static, hidden when a run is open)
                    html.Div(
                        id="header-list-info",
                        children=[
                            html.Span(
                                "Run browser",
                                style={"fontWeight": "800", "fontSize": "15px"},
                            ),
                            html.Span(
                                f"  ·  {len(index.runs)} runs  ·  {index.output_dir}",
                                style={
                                    "color": C_TEXT_FAINT,
                                    "fontSize": "11px",
                                    "marginLeft": "8px",
                                },
                            ),
                            html.Button(
                                "Compare",
                                id="compare-btn",
                                n_clicks=0,
                                disabled=True,
                                title="Select 2+ runs to enable",
                                style={
                                    "marginLeft": "auto",
                                    "padding": "6px 12px",
                                    "border": "1px solid #cfd4dc",
                                    "borderRadius": "999px",
                                    "background": C_BG_WHITE,
                                    "fontSize": "12px",
                                    "fontWeight": "600",
                                    "color": C_TEXT,
                                    "cursor": "pointer",
                                },
                            ),
                        ],
                        style=_HDR_LIST_SHOW,
                    ),
                    # Detail view: run title + badge (dynamic)
                    html.Div(id="header-run-info", children=[], style=_HDR_RUN_HIDE),
                    # Detail view: action buttons (dynamic, contains open-folder-btn)
                    html.Div(id="header-actions", children=[], style=_HDR_ACTIONS_SHOW),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "7px 16px",
                    "borderBottom": f"1px solid {C_BORDER}",
                    "background": C_BG,
                    "gap": "0",
                },
            ),
            # ── Run list view ──────────────────────────────────────────────
            dcc.Loading(
                html.Div(
                    id="run-index-view",
                    children=[
                        html.Div(
                            _build_run_sections(index), style={"padding": "16px 20px"}
                        )
                    ],
                    style={"display": "block"},
                ),
                type="circle",
                color=C_ACCENT,
                style={"position": "relative"},
            ),
            # ── Run compare view ───────────────────────────────────────────
            dcc.Loading(
                html.Div(
                    id="run-compare-view",
                    children=[],
                    style={"display": "none"},
                ),
                type="circle",
                color=C_ACCENT,
                style={"position": "relative"},
            ),
            # ── Run detail view ────────────────────────────────────────────
            html.Div(
                id="run-detail-view",
                children=[
                    # Top info: 3-column flex row
                    html.Div(
                        [
                            html.Div(
                                id="detail-overview-panel",
                                className="detail-top-overview",
                                style={
                                    "padding": "10px 14px",
                                    "borderRight": f"1px solid {C_BORDER}",
                                    "fontSize": "12px",
                                },
                            ),
                            html.Div(
                                id="detail-image-comparison",
                                className="detail-top-images",
                                style={
                                    "padding": "8px 12px",
                                    "borderRight": f"1px solid {C_BORDER}",
                                },
                            ),
                            html.Div(
                                dcc.Graph(
                                    id="detail-perf-histogram",
                                    figure=_ph("Select a run"),
                                    config={"displayModeBar": False},
                                    style={"height": "220px"},
                                ),
                                className="detail-top-perf",
                            ),
                        ],
                        className="detail-top-section",
                        style={"borderBottom": f"1px solid {C_BORDER}"},
                    ),
                    # Config accordions (injected by callback)
                    html.Div(id="detail-config-panel", children=[]),
                    # Trials (collapsible, closed by default)
                    html.Details(
                        [
                            html.Summary(
                                [
                                    html.Span("Trials", style={"fontWeight": "700"}),
                                    html.Button(
                                        "Clear",
                                        id="detail-clear-btn",
                                        n_clicks=0,
                                        style={
                                            "marginLeft": "12px",
                                            "fontSize": "11px",
                                            "padding": "1px 8px",
                                            "cursor": "pointer",
                                            "border": f"1px solid {C_BORDER}",
                                            "borderRadius": "4px",
                                            "background": C_BG_WHITE,
                                            "verticalAlign": "middle",
                                        },
                                    ),
                                ],
                                style={
                                    "fontWeight": "700",
                                    "fontSize": "12px",
                                    "cursor": "pointer",
                                    "padding": "6px 16px",
                                    "userSelect": "none",
                                },
                            ),
                            html.Div(
                                dash_table.DataTable(
                                    id="detail-trial-table",
                                    columns=[],
                                    data=[],
                                    active_cell=None,
                                    style_table={
                                        "overflowX": "auto",
                                        "maxHeight": "160px",
                                        "overflowY": "auto",
                                    },
                                    fixed_rows={"headers": True},
                                    style_header={
                                        "backgroundColor": "#f1f3f4",
                                        "fontWeight": "bold",
                                        "fontSize": "12px",
                                        "border": f"1px solid {C_BORDER}",
                                    },
                                    style_cell={
                                        "fontSize": "12px",
                                        "padding": "1px 4px",
                                        "border": f"1px solid {C_BORDER_LIGHT}",
                                        "whiteSpace": "nowrap",
                                        "cursor": "pointer",
                                    },
                                    style_data_conditional=[],
                                    markdown_options={"link_target": "_blank"},
                                ),
                                style={"padding": "0 16px 8px"},
                            ),
                        ],
                        open=False,
                        style={"borderBottom": f"1px solid {C_BORDER}"},
                    ),
                    # Plots (collapsible, open by default)
                    html.Details(
                        [
                            html.Summary(
                                "Plots",
                                style={
                                    "fontWeight": "700",
                                    "fontSize": "12px",
                                    "cursor": "pointer",
                                    "padding": "6px 16px",
                                    "userSelect": "none",
                                },
                            ),
                            dcc.Tabs(
                                [
                                    dcc.Tab(
                                        label="Evaluation",
                                        children=[
                                            dcc.Graph(
                                                id="detail-eval-chart",
                                                figure=_ph(
                                                    "Select a run to inspect it here"
                                                ),
                                                config={"displayModeBar": True},
                                            )
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Training",
                                        id="detail-training-tab",
                                        children=[
                                            dcc.Graph(
                                                id="detail-training-chart",
                                                figure=_ph(
                                                    "Select a run to inspect it here"
                                                ),
                                                config={"displayModeBar": True},
                                            )
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Pareto",
                                        children=[
                                            dcc.Graph(
                                                id="detail-pareto-chart",
                                                figure=_ph(
                                                    "Select a run to inspect it here"
                                                ),
                                                config={"displayModeBar": True},
                                            )
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Objective",
                                        id="detail-objective-tab",
                                        children=[
                                            dcc.Graph(
                                                id="detail-objective-chart",
                                                figure=_ph(
                                                    "Select a run to inspect it here"
                                                ),
                                                config={"displayModeBar": True},
                                            )
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="Duration",
                                        id="detail-duration-tab",
                                        children=[
                                            dcc.Graph(
                                                id="detail-duration-chart",
                                                figure=_ph(
                                                    "Select a run to inspect it here"
                                                ),
                                                config={"displayModeBar": False},
                                                style={"height": "160px"},
                                            ),
                                            html.Div(
                                                id="detail-duration-fine-container",
                                                children=[
                                                    dcc.Graph(
                                                        id="detail-duration-fine-sum",
                                                        figure=_ph(""),
                                                        config={
                                                            "displayModeBar": False
                                                        },
                                                        style={"height": "170px"},
                                                    ),
                                                    dcc.Graph(
                                                        id="detail-duration-fine-best",
                                                        figure=_ph(""),
                                                        config={
                                                            "displayModeBar": False
                                                        },
                                                        style={"height": "170px"},
                                                    ),
                                                ],
                                                style={"display": "none"},
                                            ),
                                        ],
                                    ),
                                ],
                                vertical=True,
                                style={"height": "100%"},
                            ),
                        ],
                        open=True,
                    ),
                    # Video (collapsible, collapsed by default)
                    html.Details(
                        [
                            html.Summary(
                                "Video",
                                style={
                                    "fontWeight": "700",
                                    "fontSize": "12px",
                                    "cursor": "pointer",
                                    "padding": "6px 16px",
                                    "userSelect": "none",
                                },
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "Render video",
                                        id="render-video-btn",
                                        n_clicks=0,
                                        style={
                                            **_action_button_style(),
                                            "padding": "7px 16px",
                                            "fontSize": "13px",
                                        },
                                    ),
                                    html.Div(id="video-section-content", children=[]),
                                ],
                                style={"padding": "10px 16px 14px"},
                            ),
                        ],
                        open=False,
                        style={"borderBottom": f"1px solid {C_BORDER}"},
                    ),
                ],
                style={"display": "none"},
            ),
            dcc.Interval(
                id="video-poll-interval",
                interval=500,
                n_intervals=0,
                disabled=True,
            ),
        ],
        style={"fontFamily": "sans-serif"},
    )

    @app.callback(
        Output("detail-action-store", "data"),
        Input("open-folder-btn", "n_clicks"),
        State("selected-run-store", "data"),
        prevent_initial_call=True,
    )
    def open_selected_run_folder(_clicks, run_path):
        if not _clicks or not run_path:
            return None
        try:
            _open_run_folder(Path(run_path))
            print(f"[dashboard] Opening folder: {run_path}")
        except Exception as exc:  # pragma: no cover
            return {"status": "error", "message": str(exc)}
        return {"status": "opened", "path": run_path}

    @app.callback(
        Output("selected-run-store", "data"),
        Output("view-mode-store", "data"),
        Output({"type": "run-index-table", "suite": ALL}, "active_cell"),
        Input("back-btn", "n_clicks"),
        Input("compare-btn", "n_clicks"),
        Input({"type": "run-index-table", "suite": ALL}, "active_cell"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "id"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def view_mode_controller(
        _back_clicks,
        _compare_clicks,
        active_cells,
        all_data,
        table_ids,
        selected_runs,
    ):
        triggered = ctx.triggered_id
        n = len(table_ids)
        noop_cells = [no_update] * n
        if triggered == "back-btn":
            return None, "list", [None] * n
        if triggered == "compare-btn":
            if not selected_runs or len(selected_runs) < 2:
                return no_update, no_update, noop_cells
            return no_update, "compare", noop_cells
        if isinstance(triggered, dict) and triggered.get("type") == "run-index-table":
            for idx, table_id in enumerate(table_ids):
                if table_id != triggered:
                    continue
                active_cell = active_cells[idx]
                if active_cell is None:
                    return no_update, no_update, noop_cells
                # Clear this table's active_cell so re-clicking the same row re-fires.
                cleared = list(noop_cells)
                cleared[idx] = None
                return (
                    all_data[idx][active_cell["row"]]["run_path"],
                    "detail",
                    cleared,
                )
        return no_update, no_update, noop_cells

    @app.callback(
        Output("selected-runs-store", "data"),
        Input({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        prevent_initial_call=True,
    )
    def aggregate_selected_runs(all_selected_rows, all_data):
        paths: list[str] = []
        for sel, rows in zip(all_selected_rows or [], all_data or [], strict=False):
            for row_idx in sel or []:
                if 0 <= row_idx < len(rows):
                    paths.append(rows[row_idx]["run_path"])
        return paths

    @app.callback(
        Output("compare-btn", "disabled"),
        Output("compare-btn", "children"),
        Output("compare-btn", "title"),
        Input("selected-runs-store", "data"),
    )
    def update_compare_btn(selected_runs):
        n = len(selected_runs or [])
        if n >= 2:
            return False, f"Compare ({n})", f"Compare {n} selected runs"
        return (
            True,
            "Compare" if n == 0 else f"Compare ({n})",
            "Select 2+ runs to enable",
        )

    @app.callback(
        Output("run-index-view", "style", allow_duplicate=True),
        Output("run-detail-view", "style", allow_duplicate=True),
        Output("run-compare-view", "style"),
        Output("back-btn", "style", allow_duplicate=True),
        Output("header-list-info", "style", allow_duplicate=True),
        Output("header-run-info", "style", allow_duplicate=True),
        Output("header-run-info", "children", allow_duplicate=True),
        Output("header-actions", "children", allow_duplicate=True),
        Input("view-mode-store", "data"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def route_view(mode, selected_runs):
        if mode == "compare":
            n = len(selected_runs or [])
            return (
                {"display": "none"},
                {"display": "none"},
                {"display": "block"},
                _BACK_VISIBLE,
                _HDR_LIST_HIDE,
                _HDR_RUN_SHOW,
                [
                    html.Span(
                        f"Comparing {n} runs",
                        style={"fontWeight": "800", "fontSize": "15px"},
                    )
                ],
                [],
            )
        if mode == "list":
            return (
                {"display": "block"},
                {"display": "none"},
                {"display": "none"},
                _BACK_HIDDEN,
                _HDR_LIST_SHOW,
                _HDR_RUN_HIDE,
                [],
                [],
            )
        # "detail" — render_selected_run already drives list/detail visibility
        # and the header content. We only need to hide the compare view.
        return (
            no_update,
            no_update,
            {"display": "none"},
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
        )

    @app.callback(
        Output("run-compare-view", "children"),
        Input("view-mode-store", "data"),
        State("selected-runs-store", "data"),
        prevent_initial_call=True,
    )
    def render_compare_view(mode, selected_runs):
        if mode != "compare":
            return no_update
        if not selected_runs or len(selected_runs) < 2:
            return [_compare_error_block("Select at least two runs to compare.")]
        return _build_compare_view(list(selected_runs))

    @app.callback(
        Output("compare-selection-store", "data"),
        Input({"type": "compare-run-cell", "idx": ALL, "metric": ALL}, "n_clicks"),
        Input({"type": "compare-clear-btn", "idx": ALL}, "n_clicks"),
        Input("view-mode-store", "data"),
        Input("selected-runs-store", "data"),
        State("compare-selection-store", "data"),
        prevent_initial_call=True,
    )
    def update_compare_selection(
        cell_clicks, clear_clicks, mode, _selected_runs, current
    ):
        triggered = ctx.triggered_id
        # Reset selection whenever we (re)enter compare mode or the run set changes.
        if triggered in ("view-mode-store", "selected-runs-store"):
            return None
        if isinstance(triggered, dict) and triggered.get("type") == "compare-clear-btn":
            # Ignore the initial mount pulse so we don't clear before any click.
            if not clear_clicks or not any(c for c in clear_clicks if c):
                return no_update
            return None
        if isinstance(triggered, dict) and triggered.get("type") == "compare-run-cell":
            # Ignore the initial "click=0" pulse that fires when buttons first mount.
            if not cell_clicks or not any(c for c in cell_clicks if c):
                return no_update
            idx = triggered.get("idx")
            if current == idx:
                return None
            return idx
        return no_update

    # ── Error-map UI: keep store state in sync with the radio/checkbox ────
    @app.callback(
        Output("detail-error-mode-store", "data"),
        Input("detail-error-mode-radio", "value"),
        prevent_initial_call=True,
    )
    def update_detail_error_mode_store(value):
        if value not in _ERROR_MODE_LABELS:
            return no_update
        return value

    @app.callback(
        Output("detail-show-stored-exr-store", "data"),
        Input("detail-show-stored-exr", "value"),
        prevent_initial_call=True,
    )
    def update_detail_show_stored_exr_store(value):
        # Component is either a Checklist (value=list) or a hidden Div (no value);
        # treat anything non-list as falsy to be safe.
        if not isinstance(value, list):
            return False
        return "on" in value

    @app.callback(
        Output("detail-image-comparison", "children", allow_duplicate=True),
        Input("detail-error-mode-store", "data"),
        Input("detail-show-stored-exr-store", "data"),
        State("selected-run-store", "data"),
        State("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def rerender_detail_image_comparison(mode, show_stored_exr, run_path, selected_row):
        if not run_path or not (Path(run_path) / "summary.json").exists():
            return no_update
        run = _get_run(run_path)
        trial = None
        if selected_row is not None and 0 <= selected_row < len(run.trials):
            trial = run.trials[selected_row]
        if trial is None:
            trial = next(
                (t for t in run.trials if t.trial_id == run.best_trial_id), None
            )
        if trial is None and run.trials:
            trial = run.trials[0]
        effective_mode = mode if mode in _ERROR_MODE_LABELS else None
        return _image_comparison_children(
            trial, mode=effective_mode, show_stored_exr=bool(show_stored_exr)
        )

    @app.callback(
        Output("compare-error-mode-store", "data"),
        Input("compare-error-mode-radio", "value"),
        prevent_initial_call=True,
    )
    def update_compare_error_mode_store(value):
        if value not in _ERROR_MODE_LABELS:
            return no_update
        return value

    @app.callback(
        Output("compare-image-grid", "children"),
        Input("compare-error-mode-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        prevent_initial_call=True,
    )
    def rerender_compare_image_grid(mode, run_paths, view_mode):
        if view_mode != "compare" or not run_paths or len(run_paths) < 2:
            return no_update
        runs = [_get_run(p) for p in run_paths if (Path(p) / "summary.json").exists()]
        if len(runs) < 2:
            return no_update
        effective_mode = mode if mode in _ERROR_MODE_LABELS else "flip"
        return _compare_image_grid(runs, mode=effective_mode)

    @app.callback(
        Output("compare-eval-chart", "figure"),
        Output("compare-pareto-chart", "figure"),
        Output("compare-metric-grid", "children"),
        Input("compare-selection-store", "data"),
        State("selected-runs-store", "data"),
        State("view-mode-store", "data"),
        prevent_initial_call=True,
    )
    def render_compare_selection(selected_idx, run_paths, mode):
        if mode != "compare" or not run_paths or len(run_paths) < 2:
            return no_update, no_update, no_update
        runs = [_get_run(p) for p in run_paths if (Path(p) / "summary.json").exists()]
        if len(runs) < 2:
            return no_update, no_update, no_update
        return (
            _make_compare_eval_figure(runs, selected_idx),
            _make_compare_pareto_figure(runs, selected_idx),
            _compare_metric_grid_children(runs, selected_idx),
        )

    @app.callback(
        Output("run-index-view", "style"),
        Output("run-detail-view", "style"),
        Output("back-btn", "style"),
        Output("header-list-info", "style"),
        Output("header-run-info", "style"),
        Output("header-run-info", "children"),
        Output("header-actions", "children"),
        Output("detail-overview-panel", "children"),
        Output("detail-image-comparison", "children"),
        Output("detail-perf-histogram", "figure"),
        Output("detail-config-panel", "children"),
        Output("detail-trial-table", "columns"),
        Output("detail-trial-table", "data"),
        Output("detail-trial-table", "style_data_conditional"),
        Output("detail-eval-chart", "figure"),
        Output("detail-training-chart", "figure"),
        Output("detail-pareto-chart", "figure"),
        Output("detail-objective-chart", "figure"),
        Output("detail-duration-chart", "figure"),
        Output("detail-training-tab", "style"),
        Output("detail-objective-tab", "style"),
        Output("detail-duration-tab", "style"),
        Output("detail-duration-fine-container", "style"),
        Output("detail-duration-fine-sum", "figure"),
        Output("detail-duration-fine-best", "figure"),
        Input("selected-run-store", "data"),
    )
    def render_selected_run(run_path):
        return _detail_layout(run_path)

    @app.callback(
        Output({"type": "run-index-table", "suite": ALL}, "data"),
        Output({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        Input({"type": "run-index-table", "suite": ALL}, "sort_by"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "selected_rows"),
        prevent_initial_call=True,
    )
    def sort_run_tables(all_sort_by, all_rows, all_selected):
        new_rows: list[list[dict]] = []
        new_selected: list[list[int]] = []
        for rows, sort_by, selected in zip(
            all_rows, all_sort_by, all_selected or [], strict=False
        ):
            sorted_rows = _sort_rows(rows, sort_by)
            selected_paths = {
                rows[i]["run_path"] for i in (selected or []) if 0 <= i < len(rows)
            }
            new_sel = [
                i
                for i, r in enumerate(sorted_rows)
                if r.get("run_path") in selected_paths
            ]
            new_rows.append(sorted_rows)
            new_selected.append(new_sel)
        return new_rows, new_selected

    @app.callback(
        Output("detail-selection-store", "data"),
        Input("detail-trial-table", "active_cell"),
        Input("detail-clear-btn", "n_clicks"),
        Input("selected-run-store", "data"),
        State("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def update_detail_selection(active_cell, _clear_clicks, selected_run, current_row):
        if not selected_run:
            return None
        triggered = ctx.triggered_id
        if triggered in (None, "detail-clear-btn", "selected-run-store"):
            return None
        if active_cell is not None:
            return active_cell["row"]
        return current_row

    @app.callback(
        Output("detail-eval-chart", "figure", allow_duplicate=True),
        Output("detail-training-chart", "figure", allow_duplicate=True),
        Output("detail-pareto-chart", "figure", allow_duplicate=True),
        Output("detail-objective-chart", "figure", allow_duplicate=True),
        Output("detail-image-comparison", "children", allow_duplicate=True),
        Output("detail-perf-histogram", "figure", allow_duplicate=True),
        Output("detail-trial-table", "style_data_conditional", allow_duplicate=True),
        Input("detail-selection-store", "data"),
        Input("selected-run-store", "data"),
        Input("download-complete-store", "data"),
        State("detail-error-mode-store", "data"),
        State("detail-show-stored-exr-store", "data"),
        prevent_initial_call=True,
    )
    def render_detail_selection(
        selected_row, run_path, _download_trigger, error_mode, show_stored_exr
    ):
        if not run_path:
            return (
                _ph("Select a run to inspect it here"),
                _ph("Select a run to inspect it here"),
                _ph("Select a run to inspect it here"),
                _ph("Select a run to inspect it here"),
                _image_comparison_children(None),
                _ph("Select a run"),
                [],
            )
        if not (Path(run_path) / "summary.json").exists():
            return (
                _ph("Download run to inspect it"),
                _ph("Download run to inspect it"),
                _ph("Download run to inspect it"),
                _ph("Download run to inspect it"),
                _image_comparison_children(None),
                _ph("Download run to inspect it"),
                [],
            )
        run = _get_run(run_path)
        selected_trial = None
        selected_id = None
        if selected_row is not None and 0 <= selected_row < len(run.trials):
            selected_trial = run.trials[selected_row]
            selected_id = selected_trial.trial_id
        # Fall back to best trial for images/histogram when nothing is selected
        display_trial = selected_trial
        if display_trial is None:
            display_trial = next(
                (t for t in run.trials if t.trial_id == run.best_trial_id), None
            )
            if display_trial is None and run.trials:
                display_trial = run.trials[0]
        _, _, base_styles = _build_table(run)
        styles = _styles_with_selection(base_styles, selected_row)
        effective_mode = error_mode if error_mode in _ERROR_MODE_LABELS else None
        return (
            _make_eval_figure(run, selected_id),
            _make_training_figure(run, selected_id),
            _make_pareto_figure(run, selected_id),
            _make_objective_figure(run, selected_id),
            _image_comparison_children(
                display_trial,
                mode=effective_mode,
                show_stored_exr=bool(show_stored_exr),
            ),
            _make_perf_histogram(run, selected_id or run.best_trial_id),
            styles,
        )

    @app.callback(
        Output("download-complete-store", "data"),
        Output("selected-run-store", "data", allow_duplicate=True),
        Output("download-status-msg", "children"),
        Input("download-run-btn", "n_clicks"),
        State("selected-run-store", "data"),
        State("download-complete-store", "data"),
        prevent_initial_call=True,
    )
    def download_remote_run(n_clicks, run_path, current_counter):
        if not n_clicks or not run_path:
            return no_update, no_update, no_update
        if _orchestrator is None:
            return no_update, no_update, "Sync not configured."
        run_id = Path(run_path).name
        print(f"[download] Downloading run '{run_id}' …")
        try:
            _orchestrator.ensure_run_local(run_id)
        except Exception as exc:
            print(f"[download] ✗ Failed: {exc}")
            return no_update, no_update, f"Download failed: {exc}"
        print(f"[download] ✓ Done: {run_id}")
        # Increment counter to trigger re-render, and re-set run_path to re-trigger detail.
        return (current_counter or 0) + 1, run_path, ""

    @app.callback(
        Output({"type": "run-index-table", "suite": ALL}, "data", allow_duplicate=True),
        Input("download-complete-store", "data"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State("selected-run-store", "data"),
        prevent_initial_call=True,
    )
    def refresh_run_table_after_download(counter, all_rows, run_path):
        if not counter or not run_path:
            return [no_update] * len(all_rows)
        run_dir = Path(run_path)
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            return [no_update] * len(all_rows)
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            new_run_index = _run_index_from_summary(run_dir, summary)
            new_row = _run_row(new_run_index)
        except Exception:
            return [no_update] * len(all_rows)
        updated = []
        for rows in all_rows:
            updated.append(
                [new_row if row.get("run_path") == run_path else row for row in rows]
            )
        return updated

    @app.callback(
        Output("run-index-view", "children"),
        Input({"type": "download-suite-btn", "suite": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def download_suite_runs(_all_clicks):
        triggered = ctx.triggered_id
        if (
            not isinstance(triggered, dict)
            or triggered.get("type") != "download-suite-btn"
        ):
            return no_update
        if _orchestrator is None:
            print("[download] Suite download requested but sync is not configured.")
            return no_update
        suite_id = triggered["suite"]
        fresh_index = load_output_index(output_dir, orchestrator=_orchestrator)
        remote_run_ids = [
            r.run_id
            for r in fresh_index.runs
            if r.suite_id == suite_id and not r.is_local
        ]
        if not remote_run_ids:
            print(f"[download] Suite '{suite_id}': no remote runs to download.")
            return no_update
        print(
            f"[download] Suite '{suite_id}': downloading {len(remote_run_ids)} run(s) …"
        )
        for run_id in remote_run_ids:
            print(f"[download]   → {run_id}")
            try:
                _orchestrator.ensure_run_local(run_id)
                print(f"[download]   ✓ {run_id}")
            except Exception as exc:
                print(f"[download]   ✗ {run_id}: {exc}")
        print(f"[download] Suite '{suite_id}': done. Rebuilding run list …")
        fresh_index = load_output_index(output_dir, orchestrator=_orchestrator)
        return [
            html.Div(_build_run_sections(fresh_index), style={"padding": "16px 20px"})
        ]

    # ── Video rendering ────────────────────────────────────────────────────

    from flask import send_from_directory  # noqa: PLC0415

    @app.server.route("/video/<filename>")
    def serve_video(filename):
        return send_from_directory(str(_temp_video_dir), filename)

    @app.callback(
        Output("video-render-store", "data"),
        Output("render-video-btn", "disabled"),
        Output("video-poll-interval", "disabled"),
        Input("selected-run-store", "data"),
        Input("detail-selection-store", "data"),
        prevent_initial_call=True,
    )
    def reset_video_on_selection_change(run_path, selected_row):
        """Reset video section whenever the run or trial selection changes."""
        if not run_path or not (Path(run_path) / "summary.json").exists():
            return (
                {
                    "status": "idle",
                    "run_path": None,
                    "trial_id": None,
                    "video_path": None,
                },
                False,
                True,
            )
        trial_id = _resolve_video_trial_id(run_path, selected_row)
        vpath = _video_path(run_path, trial_id)
        if vpath.exists():
            store = {
                "status": "done",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": str(vpath),
            }
            return store, False, True
        return (
            {
                "status": "idle",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": None,
            },
            False,
            True,
        )

    @app.callback(
        Output("video-render-store", "data", allow_duplicate=True),
        Output("render-video-btn", "disabled", allow_duplicate=True),
        Output("video-poll-interval", "disabled", allow_duplicate=True),
        Input("render-video-btn", "n_clicks"),
        State("video-render-store", "data"),
        prevent_initial_call=True,
    )
    def start_video_render(n_clicks, store):
        """Launch a render subprocess when the Render button is clicked."""
        if not n_clicks:
            return no_update, no_update, no_update
        run_path = (store or {}).get("run_path")
        if not run_path:
            return no_update, no_update, no_update
        trial_id = (store or {}).get("trial_id")
        vpath = _video_path(run_path, trial_id)
        proc_key = f"{run_path}::{trial_id}"

        # Don't re-launch if already running.
        existing = _render_procs.get(proc_key)
        if existing is not None and existing.poll() is None:
            new_store = {
                "status": "rendering",
                "run_path": run_path,
                "trial_id": trial_id,
                "video_path": str(vpath),
            }
            return new_store, True, False

        project_root = str(Path(__file__).parent.parent)
        cmd = [
            "uv",
            "run",
            "visualization/render_video.py",
            run_path,
            "--output",
            str(vpath),
        ]
        if trial_id is not None:
            cmd += ["--trial-id", trial_id]
        print(f"[video] Launching render: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=project_root)
        _render_procs[proc_key] = proc

        new_store = {
            "status": "rendering",
            "run_path": run_path,
            "trial_id": trial_id,
            "video_path": str(vpath),
        }
        return new_store, True, False

    @app.callback(
        Output("video-render-store", "data", allow_duplicate=True),
        Output("render-video-btn", "disabled", allow_duplicate=True),
        Output("video-poll-interval", "disabled", allow_duplicate=True),
        Input("video-poll-interval", "n_intervals"),
        State("video-render-store", "data"),
        prevent_initial_call=True,
    )
    def poll_video_render(n_intervals, store):
        """Check if the render subprocess has finished."""
        if (store or {}).get("status") != "rendering":
            return no_update, True, True
        run_path = store.get("run_path")
        trial_id = store.get("trial_id")
        proc_key = f"{run_path}::{trial_id}"
        proc = _render_procs.get(proc_key)
        if proc is None:
            return {**store, "status": "error"}, False, True
        ret = proc.poll()
        if ret is None:
            return no_update, no_update, no_update  # still running
        if ret == 0:
            print(f"[video] Render complete: {store.get('video_path')}")
            return {**store, "status": "done"}, False, True
        print(f"[video] Render failed (exit {ret})")
        return {**store, "status": "error"}, False, True

    @app.callback(
        Output("video-section-content", "children"),
        Input("video-render-store", "data"),
    )
    def update_video_section(store):
        """Update the video section content based on render state."""
        store = store or {}
        status = store.get("status", "idle")

        if status == "rendering":
            return [
                html.Div(
                    [
                        dcc.Loading(
                            html.Div(style={"width": "30px", "height": "30px"}),
                            type="circle",
                            color=C_ACCENT,
                        ),
                        html.Span(
                            "Rendering…",
                            style={
                                "fontSize": "12px",
                                "color": C_TEXT_MUTED,
                                "marginLeft": "10px",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "alignItems": "center",
                        "marginTop": "10px",
                    },
                )
            ]

        if status == "done":
            vpath = store.get("video_path")
            if vpath and Path(vpath).exists():
                return [
                    html.Video(
                        src=f"/video/{Path(vpath).name}",
                        controls=True,
                        autoPlay=False,
                        style={
                            "width": "100%",
                            "borderRadius": "6px",
                            "border": f"1px solid {C_BORDER_LIGHT}",
                            "marginTop": "10px",
                            "display": "block",
                            "maxHeight": "480px",
                        },
                    )
                ]

        if status == "error":
            return [
                html.Div(
                    "Render failed — check the terminal for details.",
                    style={"color": "#b42318", "fontSize": "12px", "marginTop": "8px"},
                )
            ]

        return []  # idle: nothing below the button

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Output run browser.")
    parser.add_argument(
        "run_path",
        nargs="?",
        default="output",
        help="Path to the output/ directory or a specific run directory (default: output/).",
    )
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    run_path = Path(args.run_path)
    if (run_path / "summary.json").exists():
        output_dir = run_path.parent.parent  # output/runs/<id> → output/
        initial_run_dir = run_path
    else:
        output_dir = run_path
        initial_run_dir = None

    # Try to create a sync orchestrator from environment variables.
    orchestrator = None
    if _SYNC_AVAILABLE:
        try:
            orchestrator = RunSyncOrchestrator.try_create(output_dir)  # type: ignore[union-attr]
            if orchestrator is not None:
                print("[sync] B2 orchestrator active — remote runs will be listed.")
        except Exception:
            pass

    index = load_output_index(output_dir, orchestrator=orchestrator)
    print(f"Output dir : {index.output_dir}")
    local_count = sum(1 for r in index.runs if r.is_local)
    remote_count = sum(1 for r in index.runs if not r.is_local)
    print(f"Runs found : {local_count} local, {remote_count} remote-only")
    if initial_run_dir is not None:
        print(f"Initial run : {initial_run_dir.name}")

    if initial_run_dir is not None and (initial_run_dir / "summary.json").exists():
        _get_run(str(initial_run_dir))

    app = build_app(output_dir, initial_run_dir, orchestrator=orchestrator)
    print(f"Serving at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
