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
    _compute_error_image,
    _encode_image,
    _fmt_ratio,
    _fmt_sci,
    _get_run,
    _make_eval_figure,
    _make_objective_figure,
    _make_pareto_figure,
    _make_training_figure,
    _styles_with_selection,
)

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

# ── Objective metadata — formula strings + optimize direction ───────────────
_OBJECTIVE_META: dict[str, dict] = {
    "mse_mean": {"formula": "MSE", "goal": "minimize", "uses_k": False},
    "speedup_over_error": {
        "formula": "speedup / MSE",
        "goal": "maximize",
        "uses_k": False,
    },
    "speedup_log_error": {
        "formula": "speedup · −log₁₀(MSE)",
        "goal": "maximize",
        "uses_k": False,
    },
    "log_speedup_scaled": {
        "formula": "log₁₀(speedup) / (1 + k·MSE)",
        "goal": "maximize",
        "uses_k": True,
    },
    "log_speedup_psnr": {
        "formula": "log₁₀(speedup) · PSNR",
        "goal": "maximize",
        "uses_k": False,
    },
    "clamped_speedup_log_error": {
        "formula": "max(speedup−1, 0) · −log₁₀(MSE)",
        "goal": "maximize",
        "uses_k": False,
    },
    "speedup_minus1_log_error": {
        "formula": "(speedup−1) · −log₁₀(MSE)",
        "goal": "maximize",
        "uses_k": False,
    },
}


def _fmt_objective(obj: Any) -> str:
    if obj is None:
        return "—"
    if isinstance(obj, dict):
        name = str(obj.get("name") or "")
        k_val = obj.get("k")
    else:
        name = str(obj)
        k_val = None
    meta = _OBJECTIVE_META.get(name)
    if meta is None:
        return name or "—"
    goal_symbol = "↓ min" if meta["goal"] == "minimize" else "↑ max"
    formula = meta["formula"]
    if meta["uses_k"] and k_val is not None:
        formula = formula.replace("k", _fmt_scalar(k_val))
    return f"{formula}  ({goal_symbol})"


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
                style={"fontWeight": "700", "cursor": "pointer", "fontSize": "12px"},
            ),
            html.Div(
                [
                    _dataset_card(run),
                    _config_card("Model" if backend != "lut" else "LUT", model_rows),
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
    if column_id in {"best_mse", "best_speedup"} and isinstance(value, str):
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


def _overview_panel_children(run: RunData) -> list:
    """Key run stats for the top-left overview panel."""
    objective_raw = (run.config.get("optimization") or {}).get("objective")
    signature = _signature_details(run)

    # suite_id lives in summary.json but not on RunData
    suite_id: str | None = None
    try:
        with open(run.run_dir / "summary.json") as _f:
            suite_id = json.load(_f).get("suite_id")
    except Exception:
        pass

    items: list[tuple[str, str]] = [
        ("shader", _fmt_scalar(run.shader_id)),
        ("target", signature["signature"]),
        ("trials", str(len(run.trials))),
        ("best", _fmt_scalar(run.best_trial_id) if run.best_trial_id else "—"),
        ("objective", _fmt_objective(objective_raw)),
    ]
    if suite_id:
        items.insert(1, ("suite", str(suite_id)))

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


def _image_comparison_children(trial: Any) -> list:
    """Three images side-by-side: Reference | Inference | Error (|ref−inf|)."""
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
        _compute_error_image(trial.reference_image_path, trial.inference_image_path)
        if trial.reference_image_path and trial.inference_image_path
        else None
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
        html.Div(
            [
                _img_col("Reference", ref_src),
                _img_col("Inference", inf_src),
                _img_col("Error (|ref−inf|)", err_src),
            ],
            style={"display": "flex", "gap": "6px"},
        ),
    ]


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
        "best_mse": _fmt_sci(run.mse_mean) if is_success else "—",
        "best_speedup": _fmt_ratio(run.speedup_ratio_mean) if is_success else "—",
        "objective": _fmt_objective(run.objective_name) if is_success else "—",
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
            {"name": "best MSE", "id": "best_mse"},
            {"name": "best speedup", "id": "best_speedup"},
            {"name": "objective", "id": "objective"},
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


def _detail_layout(run_path: str | None):
    """Return 18-tuple consumed by render_selected_run callback."""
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
        )

    run = _get_run(run_path)
    columns, rows, base_styles = _build_table(run)
    styles = _styles_with_selection(base_styles, None)
    best_trial = next((t for t in run.trials if t.trial_id == run.best_trial_id), None)
    if best_trial is None and run.trials:
        best_trial = run.trials[0]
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
                                ],
                                vertical=True,
                                style={"height": "100%"},
                            ),
                        ],
                        open=True,
                    ),
                ],
                style={"display": "none"},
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
        for idx, table_id in enumerate(table_ids):
            if table_id == triggered:
                active_cell = active_cells[idx]
                if active_cell is None:
                    return None
                return all_data[idx][active_cell["row"]]["run_path"]
        return None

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
        prevent_initial_call=True,
    )
    def render_detail_selection(selected_row, run_path, _download_trigger):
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
        return (
            _make_eval_figure(run, selected_id),
            _make_training_figure(run, selected_id),
            _make_pareto_figure(run, selected_id),
            _make_objective_figure(run, selected_id),
            _image_comparison_children(display_trial),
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
