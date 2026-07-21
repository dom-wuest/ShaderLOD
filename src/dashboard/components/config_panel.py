"""Overview panel, run-config snapshot, dataset stats, and header actions."""

from __future__ import annotations

import json
from typing import Any

from dash import dcc, html

from plots.frame_timeline import make_frame_timeline_figure
from run_data import RunData, extract_objective_dict
from run_data.signature import _is_vector_type, _signature_details

from ..theme import C_TEXT, C_TEXT_FAINT, _action_button_style
from .formatting import (
    _backend_badge,
    _fmt_constraints,
    _fmt_duration,
    _fmt_interval,
    _fmt_objective,
    _fmt_range_value,
    _fmt_scalar,
    _fmt_status,
    _method_label,
    _metric_short_label,
    _optimizer_label,
    _relative_run_path,
)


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


def _fmt_config_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt_scalar(item) for item in value)
    return _fmt_scalar(value)


def _fmt_operator_list(value: Any) -> str:
    """Render a PySR operator list — annotated entries show their cost: ``sin(3)``."""
    if not isinstance(value, (list, tuple)):
        return _fmt_config_value(value)
    parts = []
    for item in value:
        if isinstance(item, dict):
            op = _fmt_scalar(item.get("op"))
            cost = item.get("cost")
            parts.append(f"{op}({cost})" if cost is not None else op)
        else:
            parts.append(_fmt_scalar(item))
    return ", ".join(parts)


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
                figure=make_frame_timeline_figure(run),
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
            _config_item(
                "binary ops", _fmt_operator_list(model_cfg.get("binary_operators"))
            ),
            _config_item(
                "unary ops", _fmt_operator_list(model_cfg.get("unary_operators"))
            ),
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


def _fmt_count(n: int) -> str:
    """Human-readable large integer, e.g. 2_400_000 -> '2.4M'."""
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= threshold:
            return f"{n / threshold:.1f}{suffix}"
    return str(int(n))


def _pysr_overview_items(stats: dict) -> list[tuple[str, str]]:
    """Extra overview rows for PySR runs (see RunData.pysr_stats)."""
    front_sizes = stats.get("front_sizes") or []
    items: list[tuple[str, str]] = [
        ("HoF size", str(stats.get("hall_of_fame_total", "—"))),
        ("per output", " × ".join(str(s) for s in front_sizes) or "—"),
        ("exhaustive", _fmt_count(stats["exhaustive_combinations"]))
        if "exhaustive_combinations" in stats
        else ("exhaustive", "—"),
        ("rendered", str(stats.get("candidates_rendered", "—"))),
        ("eval pareto", str(stats.get("eval_pareto_size", "—"))),
        ("~searched", f"~{_fmt_count(stats['est_expressions_searched'])}")
        if "est_expressions_searched" in stats
        else ("~searched", "—"),
    ]
    return items


def _overview_panel_children(run: RunData) -> list:
    """Key run stats for the top-left overview panel."""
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
    if run.backend == "pysr" and getattr(run, "pysr_stats", None):
        items.extend(_pysr_overview_items(run.pysr_stats))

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


def _remote_header_actions(*, sync_available: bool) -> list:
    """Download button for the header actions area when a remote run is selected."""
    from ..theme import C_ACCENT

    if not sync_available:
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
