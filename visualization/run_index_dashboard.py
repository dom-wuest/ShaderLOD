"""Output-wide dashboard for browsing every run in an output directory.

Usage:
    uv run python visualization/run_index_dashboard.py output/
    uv run python visualization/run_index_dashboard.py output/runs/Xds3zN_sdSphere_2026-05-13_125242_a1b2
    uv run python visualization/run_index_dashboard.py output/ --port 8051
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from loader import OutputIndexData, RunIndexData, load_output_index  # noqa: E402
from loader import RunData, _run_index_from_summary  # noqa: E402
from sweep_dashboard import (  # noqa: E402
    _build_table,
    _fmt_ratio,
    _fmt_sci,
    _get_run,
    _image_panel_children,
    _make_eval_figure,
    _make_pareto_figure,
    _make_training_figure,
    _styles_with_selection,
)

try:
    from sync.orchestrator import RunSyncOrchestrator, SyncError  # type: ignore[import]

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]
    SyncError = Exception  # type: ignore[assignment,misc]

# Module-level orchestrator — set once in build_app(), used in callbacks.
_orchestrator: Any = None


_BACKEND_BADGES = {
    "mlp": {"icon": "🧠", "label": "MLP", "background": "#e8f0fe", "color": "#1d4ed8"},
    "lut": {"icon": "📊", "label": "LUT", "background": "#fff4db", "color": "#b45309"},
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


def _fmt_duration(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}s"


def _fmt_status(value: str) -> str:
    return value.capitalize()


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
    return html.Details(
        [
            html.Summary(
                "Dataset collection stats",
                style={"fontWeight": "800", "cursor": "pointer"},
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
        ],
        open=False,
        style={
            "padding": "10px 12px",
            "margin": "0 20px 12px",
            "border": "1px solid #ddd",
            "borderRadius": "8px",
            "background": "#fafafa",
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
                html.Span(run.run_id, style={"fontSize": "22px", "fontWeight": "800"}),
                _backend_badge(run.backend),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "10px",
                "flexWrap": "wrap",
            },
        ),
        html.Div(
            [
                html.Span(
                    f"shader {run.shader_id} · target {run.target_function} · trials {len(run.trials)} · best {run.best_trial_id or '—'}",
                    style={"color": "#555", "fontSize": "13px"},
                )
            ]
        ),
        html.Div(
            [
                html.Span(
                    [
                        html.Span("Signature: ", style={"color": "#666"}),
                        html.Span(signature["signature"], style={"fontWeight": "700"}),
                    ],
                    style={"fontSize": "13px"},
                ),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "flexWrap": "wrap",
            },
        ),
        html.Div(
            [
                html.Span(
                    f"Input dims: {signature['input_dims'] if signature['input_dims'] is not None else '—'}",
                    style={"fontSize": "12px", "color": "#555"},
                ),
                html.Span(
                    f"Output dims: {signature['output_dims'] if signature['output_dims'] is not None else '—'}",
                    style={"fontSize": "12px", "color": "#555"},
                ),
                html.Span(
                    f"Params: {', '.join(signature['param_names']) if signature['param_names'] else '—'}",
                    style={"fontSize": "12px", "color": "#555"},
                ),
                html.Span(
                    f"Source: {signature['source']}"
                    if signature["source"]
                    else "Source: —",
                    style={"fontSize": "12px", "color": "#888"},
                ),
            ],
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
        ),
        html.Div(
            header_links, style={"display": "flex", "gap": "8px", "flexWrap": "wrap"}
        ),
    ]


def _config_sections(run: RunData) -> list:
    """Return [run-config Details, dataset-stats Details] for the config panel."""
    signature = _signature_details(run)
    config = run.config
    optimization = config.get("optimization", {}) or {}
    evaluation = config.get("evaluation", {}) or {}
    backend = (optimization.get("backend") or run.backend or "").lower()
    varied_keys = set(run.varied_hparam_keys)

    if backend == "lut":
        model_cfg = optimization.get("lut_defaults", {}) or {}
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
    else:
        model_cfg = optimization.get("model_defaults", {}) or {}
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
                style={"fontWeight": "800", "cursor": "pointer"},
            ),
            html.Div(
                [
                    _dataset_card(run),
                    _config_card("Model" if backend != "lut" else "LUT", model_rows),
                    _config_card("Evaluation", evaluation_rows),
                ],
                style={
                    "display": "flex",
                    "gap": "12px",
                    "flexWrap": "wrap",
                    "paddingTop": "10px",
                },
            ),
        ],
        open=False,
        style={
            "padding": "10px 12px",
            "margin": "0 20px 12px",
            "border": "1px solid #ddd",
            "borderRadius": "8px",
            "background": "#fafafa",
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
    if column_id in {"mse_mean", "speedup_mean"} and isinstance(value, str):
        return float(value)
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


def _run_row(run: RunIndexData) -> dict:
    is_success = run.status == "success"
    return {
        "run_path": str(run.run_dir),
        "shader_id": run.shader_id,
        "target_function": run.target_function,
        "started_at": run.started_at_label,
        "suite_id": run.suite_id or "—",
        "total_duration_s": _fmt_duration(run.total_duration_s),
        "status": _fmt_status(run.status),
        "mse_mean": _fmt_sci(run.mse_mean) if is_success else "—",
        "speedup_mean": _fmt_ratio(run.speedup_ratio_mean) if is_success else "—",
        "backend": run.backend,
        "is_local": run.is_local,
    }


def _make_run_table(table_id: Any, rows: list[dict]) -> dash_table.DataTable:
    return dash_table.DataTable(
        id=table_id,
        columns=[
            {"name": "shader-id", "id": "shader_id"},
            {"name": "target-function", "id": "target_function"},
            {"name": "date + time", "id": "started_at"},
            {"name": "suite-id", "id": "suite_id"},
            {"name": "total duration", "id": "total_duration_s"},
            {"name": "success / failure", "id": "status"},
            {"name": "mse_mean", "id": "mse_mean"},
            {"name": "speedup mean", "id": "speedup_mean"},
            {"name": "backend", "id": "backend"},
        ],
        data=rows,
        active_cell=None,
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
                    "if": {"filter_query": '{status} = "Failure"'},
                    "backgroundColor": "#fff5f5",
                    "color": "#7f1d1d",
                },
                {
                    "if": {"filter_query": '{status} = "Success"'},
                    "backgroundColor": "#f7fff7",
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
        suite_rows = [
            _run_row(run) for run in index.runs if run.suite_id == suite.suite_id
        ]
        children.append(
            html.Details(
                [
                    html.Summary(
                        f"{suite.suite_id} ({len(suite_rows)} runs)",
                        style={"fontWeight": "bold", "cursor": "pointer"},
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
        **{"data-run-path": run_path},
        style={
            **_action_button_style(accent="#e0f2fe"),
            "color": "#0369a1",
            "border": "1px solid #7dd3fc",
        },
    )
    return [
        html.Div(
            [
                html.Span(run_id, style={"fontSize": "22px", "fontWeight": "800"}),
                _remote_badge(),
            ],
            style={"display": "flex", "alignItems": "center", "gap": "10px"},
        ),
        html.Div(
            "This run is stored in B2 and has not been downloaded yet.",
            style={"color": "#555", "fontSize": "13px", "marginTop": "6px"},
        ),
        html.Div(
            [download_btn],
            style={"display": "flex", "gap": "8px", "marginTop": "10px"},
        ),
        html.Div(
            id="download-status-msg",
            style={"color": "#b91c1c", "fontSize": "12px", "marginTop": "6px"},
        ),
    ]


def _detail_layout(run_path: str | None):
    if not run_path:
        return (
            {"display": "block"},
            {"display": "none"},
            {"display": "none"},
            [],
            [],
            [],
            [],
            [],
            _placeholder_figure("Select a run to inspect it here"),
            _placeholder_figure("Select a run to inspect it here"),
            _placeholder_figure("Select a run to inspect it here"),
            _image_panel_children(None),
        )

    # Remote-only run: summary.json not present locally yet.
    if not (Path(run_path) / "summary.json").exists():
        return (
            {"display": "none"},
            {"display": "block"},
            {"display": "none"},
            html.Div(_remote_run_placeholder(run_path), style={"alignSelf": "center"}),
            [],
            [],
            [],
            [],
            _placeholder_figure("Download run to inspect it"),
            _placeholder_figure("Download run to inspect it"),
            _placeholder_figure("Download run to inspect it"),
            _image_panel_children(None),
        )

    run = _get_run(run_path)
    signature = _signature_details(run)
    columns, rows, base_styles = _build_table(run)
    styles = _styles_with_selection(base_styles, None)
    return (
        {"display": "none"},
        {"display": "block"},
        {"display": "inline-block", "marginRight": "14px"},
        html.Div(
            _detail_header_children(run, signature), style={"alignSelf": "center"}
        ),
        _config_sections(run),
        columns,
        rows,
        styles,
        _make_eval_figure(run, None),
        _make_training_figure(run, None),
        _make_pareto_figure(run, None),
        _image_panel_children(None),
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

    app = Dash(__name__, title="Output run browser")
    app.layout = html.Div(
        [
            dcc.Store(id="selected-run-store", data=initial_run_path),
            dcc.Store(id="detail-selection-store", data=None),
            dcc.Store(id="detail-action-store", data=None),
            dcc.Store(id="download-complete-store", data=0),
            html.Div(
                [
                    html.H2(
                        "Run browser",
                        style={"margin": 0, "fontSize": "22px"},
                    ),
                    html.Div(
                        f"{len(index.runs)} runs discovered in {index.output_dir}",
                        style={"color": "#666", "marginTop": "4px"},
                    ),
                ],
                style={
                    "padding": "14px 20px",
                    "borderBottom": "1px solid #dee2e6",
                    "background": "#f8f9fa",
                },
            ),
            html.Div(
                html.Button(
                    "Back to run list",
                    id="back-btn",
                    n_clicks=0,
                    style={
                        "margin": "10px 20px 0",
                        "fontSize": "12px",
                        "padding": "4px 10px",
                        "cursor": "pointer",
                        "border": "1px solid #ccc",
                        "borderRadius": "4px",
                        "background": "white",
                        "display": "none",
                    },
                ),
                style={"padding": "0 0 0"},
            ),
            html.Div(
                id="run-index-view",
                children=[
                    html.Div(
                        _build_run_sections(index),
                        style={"padding": "16px 20px"},
                    )
                ],
                style={"display": "block"},
            ),
            html.Div(
                id="run-detail-view",
                children=[
                    html.Div(
                        [
                            html.Button(
                                "Open run folder",
                                id="open-folder-btn",
                                n_clicks=0,
                                disabled=True,
                                type="button",
                                style={**_action_button_style(), "flexShrink": "0"},
                            ),
                            html.Div(
                                id="detail-header-info",
                                style={
                                    "alignSelf": "center",
                                    "fontSize": "13px",
                                },
                            ),
                        ],
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "10px",
                            "padding": "10px 20px",
                            "background": "#f8f9fa",
                            "borderBottom": "1px solid #dee2e6",
                        },
                    ),
                    html.Div(id="detail-config-panel", children=[]),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        "Trials",
                                        style={
                                            "fontWeight": "bold",
                                            "fontSize": "14px",
                                        },
                                    ),
                                    html.Button(
                                        "Clear selection",
                                        id="detail-clear-btn",
                                        n_clicks=0,
                                        style={
                                            "marginLeft": "14px",
                                            "fontSize": "12px",
                                            "padding": "3px 10px",
                                            "cursor": "pointer",
                                            "border": "1px solid #ccc",
                                            "borderRadius": "4px",
                                            "background": "white",
                                        },
                                    ),
                                ],
                                style={"marginBottom": "8px"},
                            ),
                            dash_table.DataTable(
                                id="detail-trial-table",
                                columns=[],
                                data=[],
                                active_cell=None,
                                style_table={
                                    "overflowX": "auto",
                                    "maxHeight": "220px",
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
                                    "padding": "1px 1px",
                                    "border": "1px solid #eee",
                                    "whiteSpace": "nowrap",
                                    "cursor": "pointer",
                                },
                                style_data_conditional=[],
                                markdown_options={"link_target": "_blank"},
                            ),
                        ],
                        style={
                            "padding": "12px 20px",
                            "borderBottom": "1px solid #dee2e6",
                        },
                    ),
                    html.Div(
                        [
                            html.Div(
                                dcc.Tabs(
                                    [
                                        dcc.Tab(
                                            label="Evaluation",
                                            children=[
                                                dcc.Graph(
                                                    id="detail-eval-chart",
                                                    figure=_placeholder_figure(
                                                        "Select a run to inspect it here"
                                                    ),
                                                    config={"displayModeBar": True},
                                                )
                                            ],
                                        ),
                                        dcc.Tab(
                                            label="Training",
                                            children=[
                                                dcc.Graph(
                                                    id="detail-training-chart",
                                                    figure=_placeholder_figure(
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
                                                    figure=_placeholder_figure(
                                                        "Select a run to inspect it here"
                                                    ),
                                                    config={"displayModeBar": True},
                                                )
                                            ],
                                        ),
                                    ]
                                ),
                                style={"flex": "1 1 0", "minWidth": 0},
                            ),
                            html.Div(
                                id="detail-image-panel",
                                children=_image_panel_children(None),
                                style={
                                    "width": "300px",
                                    "flexShrink": "0",
                                    "overflowY": "auto",
                                    "padding": "16px",
                                    "borderLeft": "1px solid #dee2e6",
                                    "background": "#fafafa",
                                },
                            ),
                        ],
                        style={"display": "flex"},
                    ),
                ],
                style={"display": "none"},
            ),
        ],
        style={"fontFamily": "sans-serif"},
    )

    @app.callback(
        Output("open-folder-btn", "disabled"),
        Input("selected-run-store", "data"),
    )
    def toggle_open_folder_btn(run_path):
        if not run_path:
            return True
        return not (Path(run_path) / "summary.json").exists()

    @app.callback(
        Output("detail-action-store", "data"),
        Input("open-folder-btn", "n_clicks"),
        State("selected-run-store", "data"),
        prevent_initial_call=True,
    )
    def open_selected_run_folder(_clicks, run_path):
        if not run_path:
            return None

        try:
            _open_run_folder(Path(run_path))
        except Exception as exc:  # pragma: no cover - platform-specific fallback
            return {"status": "error", "message": str(exc)}
        return {"status": "opened", "path": run_path}

    @app.callback(
        Output("selected-run-store", "data"),
        Input({"type": "run-index-table", "suite": ALL}, "active_cell"),
        Input("back-btn", "n_clicks"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        State({"type": "run-index-table", "suite": ALL}, "id"),
        prevent_initial_call=True,
    )
    def update_selected_run(active_cells, _back_clicks, all_data, table_ids):
        triggered = ctx.triggered_id
        if triggered == "back-btn":
            return None
        if not isinstance(triggered, dict):
            return None

        for index, table_id in enumerate(table_ids):
            if table_id == triggered:
                active_cell = active_cells[index]
                if active_cell is None:
                    return None
                row = all_data[index][active_cell["row"]]
                return row["run_path"]
        return None

    @app.callback(
        Output("run-index-view", "style"),
        Output("run-detail-view", "style"),
        Output("back-btn", "style"),
        Output("detail-header-info", "children"),
        Output("detail-config-panel", "children"),
        Output("detail-trial-table", "columns"),
        Output("detail-trial-table", "data"),
        Output("detail-trial-table", "style_data_conditional"),
        Output("detail-eval-chart", "figure"),
        Output("detail-training-chart", "figure"),
        Output("detail-pareto-chart", "figure"),
        Output("detail-image-panel", "children"),
        Input("selected-run-store", "data"),
    )
    def render_selected_run(run_path):
        return _detail_layout(run_path)

    @app.callback(
        Output({"type": "run-index-table", "suite": ALL}, "data"),
        Input({"type": "run-index-table", "suite": ALL}, "sort_by"),
        State({"type": "run-index-table", "suite": ALL}, "data"),
        prevent_initial_call=True,
    )
    def sort_run_tables(all_sort_by, all_rows):
        return [
            _sort_rows(rows, sort_by)
            for rows, sort_by in zip(all_rows, all_sort_by, strict=False)
        ]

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
        Output("detail-eval-chart", "figure"),
        Output("detail-training-chart", "figure"),
        Output("detail-pareto-chart", "figure"),
        Output("detail-image-panel", "children"),
        Output("detail-trial-table", "style_data_conditional"),
        Input("detail-selection-store", "data"),
        Input("selected-run-store", "data"),
        Input("download-complete-store", "data"),
    )
    def render_detail_selection(selected_row, run_path, _download_trigger):
        if not run_path:
            return (
                _placeholder_figure("Select a run to inspect it here"),
                _placeholder_figure("Select a run to inspect it here"),
                _placeholder_figure("Select a run to inspect it here"),
                _image_panel_children(None),
                [],
            )

        if not (Path(run_path) / "summary.json").exists():
            return (
                _placeholder_figure("Download run to inspect it"),
                _placeholder_figure("Download run to inspect it"),
                _placeholder_figure("Download run to inspect it"),
                _image_panel_children(None),
                [],
            )

        run = _get_run(run_path)
        selected_trial = None
        selected_id = None
        if selected_row is not None and 0 <= selected_row < len(run.trials):
            selected_trial = run.trials[selected_row]
            selected_id = selected_trial.trial_id

        _, _, base_styles = _build_table(run)
        styles = _styles_with_selection(base_styles, selected_row)

        return (
            _make_eval_figure(run, selected_id),
            _make_training_figure(run, selected_id),
            _make_pareto_figure(run, selected_id),
            _image_panel_children(selected_trial),
            styles,
        )

    @app.callback(
        Output("download-complete-store", "data"),
        Output("selected-run-store", "data", allow_duplicate=True),
        Input("download-run-btn", "n_clicks"),
        State("selected-run-store", "data"),
        State("download-complete-store", "data"),
        prevent_initial_call=True,
    )
    def download_remote_run(n_clicks, run_path, current_counter):
        if not n_clicks or not run_path or _orchestrator is None:
            return no_update, no_update
        run_id = Path(run_path).name
        try:
            _orchestrator.ensure_run_local(run_id)
        except Exception:
            return no_update, no_update
        # Increment counter to trigger re-render, and re-set run_path to re-trigger detail.
        return (current_counter or 0) + 1, run_path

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
