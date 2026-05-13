"""Interactive dashboard for comparing hyperparam trials within a single run.

Usage:
    uv run python visualization/sweep_dashboard.py output/Xds3zN_2026-05-06_132443
    uv run python visualization/sweep_dashboard.py output/              # uses latest run
    uv run python visualization/sweep_dashboard.py output/Xds3zN_2026-05-06_132443 --port 8051
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path
from typing import Any

import plotly.colors
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
from loader import RunData, TrialData, load_run  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLORS: list[str] = plotly.colors.qualitative.D3
_SHADERTOY_BASE = "https://www.shadertoy.com/view"
_WANDB_BASE = "https://wandb.ai"

# ---------------------------------------------------------------------------
# Run cache — safe for a single-user local tool
# ---------------------------------------------------------------------------

_run_cache: dict[str, RunData] = {}


def _get_run(run_dir_str: str) -> RunData:
    if run_dir_str not in _run_cache:
        _run_cache[run_dir_str] = load_run(run_dir_str)
    return _run_cache[run_dir_str]


# ---------------------------------------------------------------------------
# Output directory scanning
# ---------------------------------------------------------------------------


def _scan_runs(output_dir: Path) -> list[dict[str, str]]:
    """Dropdown options sorted newest-first (by datetime suffix in folder name)."""
    options = []
    for d in output_dir.iterdir():
        if d.is_dir() and (d / "summary.json").exists():
            options.append({"label": d.name, "value": str(d)})

    def _sort_key(opt: dict) -> str:
        parts = opt["label"].rsplit("_", 2)
        return "_".join(parts[-2:]) if len(parts) >= 3 else opt["label"]

    options.sort(key=_sort_key, reverse=True)
    return options


# ---------------------------------------------------------------------------
# Colour utilities
# ---------------------------------------------------------------------------


def _parse_hex(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _parse_hex(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------
# Label / formatting helpers
# ---------------------------------------------------------------------------


def _trial_label(trial: TrialData, varied_keys: list[str]) -> str:
    if not varied_keys:
        return trial.trial_id
    return ", ".join(f"{k}={_fmt_val(trial.hparams.get(k))}" for k in varied_keys)


def _fmt_val(val: Any) -> str:
    if isinstance(val, float):
        if val != 0 and (abs(val) < 1e-3 or abs(val) >= 1e4):
            return f"{val:.3e}"
        return f"{val:.4g}"
    return str(val)


def _fmt_sci(val: float | None) -> str:
    return "—" if val is None else f"{val:.3e}"


def _fmt_ratio(val: float | None) -> str:
    return "—" if val is None else f"{val:.3f}"


# ---------------------------------------------------------------------------
# Image encoding
# ---------------------------------------------------------------------------


def _encode_image(path: Path) -> str:
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def _make_eval_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Three tall stacked charts: reference time, inference time, correctness."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Reference render time (ms)",
            "Inference time (ms)",
            "Correctness error (MSE)",
        ],
        vertical_spacing=0.06,
    )

    for idx, trial in enumerate(run.trials):
        color = COLORS[idx % len(COLORS)]
        is_selected = selected_id is None or trial.trial_id == selected_id
        line_opacity = 1.0 if is_selected else 0.12
        band_alpha = 0.15 if is_selected else 0.03
        label = _trial_label(trial, run.varied_hparam_keys)
        group = trial.trial_id

        ph = trial.performance_history
        if ph:
            steps = [h["perf/step"] for h in ph]
            for row, mean_key, min_key, max_key in [
                (
                    1,
                    "perf/reference/mean_ms",
                    "perf/reference/min_ms",
                    "perf/reference/max_ms",
                ),
                (
                    2,
                    "perf/inference/mean_ms",
                    "perf/inference/min_ms",
                    "perf/inference/max_ms",
                ),
            ]:
                mean_v = [h[mean_key] for h in ph]
                min_v = [h[min_key] for h in ph]
                max_v = [h[max_key] for h in ph]

                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=min_v,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=group,
                    ),
                    row=row,
                    col=1,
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
                        legendgroup=group,
                    ),
                    row=row,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=mean_v,
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=2),
                        opacity=line_opacity,
                        legendgroup=group,
                        showlegend=False,
                        hovertemplate=f"{label}<br>step=%{{x}}<br>%{{y:.4f}} ms<extra></extra>",
                    ),
                    row=row,
                    col=1,
                )

        ch = trial.correctness_history
        if ch:
            steps = [h["correctness/step"] for h in ch]
            errors = [h["correctness/error"] for h in ch]
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=errors,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=2),
                    opacity=line_opacity,
                    legendgroup=group,
                    showlegend=False,
                    hovertemplate=f"{label}<br>step=%{{x}}<br>error=%{{y:.3e}}<extra></extra>",
                ),
                row=3,
                col=1,
            )

    fig.update_yaxes(title_text="ms", row=1, col=1)
    fig.update_yaxes(title_text="ms", row=2, col=1)
    fig.update_yaxes(title_text="MSE", type="log", row=3, col=1)
    fig.update_xaxes(title_text="Trajectory step", row=3, col=1)
    fig.update_layout(
        height=1500,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=40),
        uirevision=run.run_id,
    )
    return fig


def _make_training_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Two tall stacked charts: training loss and validation loss per epoch."""
    loss_metric = next(
        (
            t.training_history.loss_metric
            for t in run.trials
            if t.training_history and t.training_history.has_data
        ),
        "L2Relative",
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            f"Training loss  ({loss_metric})",
            f"Validation loss  ({loss_metric})",
        ],
        vertical_spacing=0.08,
    )

    any_data = False
    for idx, trial in enumerate(run.trials):
        th = trial.training_history
        if th is None or not th.has_data:
            continue
        any_data = True
        color = COLORS[idx % len(COLORS)]
        is_selected = selected_id is None or trial.trial_id == selected_id
        label = _trial_label(trial, run.varied_hparam_keys)
        common = dict(
            mode="lines",
            line=dict(color=color, width=2),
            opacity=1.0 if is_selected else 0.12,
            legendgroup=trial.trial_id,
            showlegend=False,
            hovertemplate=f"{label}<br>epoch=%{{x}}<br>loss=%{{y:.4e}}<extra></extra>",
        )
        fig.add_trace(
            go.Scatter(x=th.epochs, y=th.train_loss, name=label, **common), row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=th.epochs, y=th.val_loss, name=label, **common), row=2, col=1
        )

    if not any_data:
        fig.add_annotation(
            text="No training history available<br>(W&amp;B local files not found)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )

    fig.update_yaxes(title_text="Loss", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Loss", type="log", row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_layout(
        height=1050,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=40),
        uirevision=run.run_id,
    )
    return fig


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------


def _build_table(run: RunData) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (columns, rows, base_style_conditions) for the DataTable."""
    varied = run.varied_hparam_keys

    columns = [{"name": "trial_id", "id": "trial_id"}]
    for key in varied:
        columns.append({"name": key, "id": key})
    columns += [
        {"name": "error_mean", "id": "error_mean"},
        {"name": "speedup", "id": "speedup"},
        {
            "name": "W&B run",
            "id": "wb_name",
            "type": "text",
            "presentation": "markdown",
        },
        {"name": "status", "id": "status"},
    ]

    wandb_run_url_base = (
        f"{_WANDB_BASE}/{run.wandb_entity}/{run.wandb_project}/runs"
        if run.wandb_entity and run.wandb_project
        else None
    )

    rows: list[dict] = []
    for trial in run.trials:
        row: dict = {"trial_id": trial.trial_id}
        for key in varied:
            row[key] = _fmt_val(trial.hparams.get(key))
        row["error_mean"] = _fmt_sci(trial.error_mean)
        row["speedup"] = _fmt_ratio(trial.speedup_ratio)
        if trial.wandb_run_name and wandb_run_url_base:
            row["wb_name"] = (
                f"[↗ {trial.wandb_run_name}]({wandb_run_url_base}/{trial.trial_id})"
            )
        else:
            row["wb_name"] = trial.wandb_run_name or "—"
        row["status"] = trial.status
        rows.append(row)

    # Per-row color border and best-trial highlight
    styles: list[dict] = []
    for idx, trial in enumerate(run.trials):
        color = COLORS[idx % len(COLORS)]
        styles.append({"if": {"row_index": idx}, "borderLeft": f"5px solid {color}"})
        if trial.trial_id == run.best_trial_id:
            styles.append({"if": {"row_index": idx}, "backgroundColor": "#f0fff0"})

    return columns, rows, styles


def _styles_with_selection(
    base_styles: list[dict], selected_row: int | None
) -> list[dict]:
    styles = list(base_styles)
    if selected_row is not None:
        styles.append(
            {
                "if": {"row_index": selected_row},
                "backgroundColor": "#dbeafe",
                "fontWeight": "bold",
            }
        )
    return styles


# ---------------------------------------------------------------------------
# Image panel
# ---------------------------------------------------------------------------


def _image_panel_children(trial: TrialData | None) -> list:
    if trial is None:
        return [
            html.P(
                "Select a trial to view images",
                style={
                    "color": "#aaa",
                    "fontStyle": "italic",
                    "textAlign": "center",
                    "marginTop": "24px",
                    "fontSize": "13px",
                },
            )
        ]

    children: list = [
        html.P(
            trial.wandb_run_name or trial.trial_id,
            style={"fontWeight": "bold", "margin": "0 0 12px", "fontSize": "13px"},
        )
    ]
    for label, path in [
        ("Reference", trial.reference_image_path),
        ("Inference", trial.inference_image_path),
    ]:
        children.append(
            html.P(
                label,
                style={
                    "fontWeight": "bold",
                    "margin": "8px 0 4px",
                    "fontSize": "12px",
                    "color": "#555",
                },
            )
        )
        if path is not None:
            children.append(
                html.Img(
                    src=_encode_image(path),
                    style={
                        "width": "100%",
                        "borderRadius": "4px",
                        "border": "1px solid #ddd",
                        "display": "block",
                    },
                )
            )
        else:
            children.append(
                html.P(
                    "(not available)",
                    style={"color": "#aaa", "fontStyle": "italic", "fontSize": "12px"},
                )
            )
    return children


# ---------------------------------------------------------------------------
# Header info children
# ---------------------------------------------------------------------------


def _header_info_children(run: RunData) -> list:
    """Dash children for the run-info area: shader link, W&B sweep link, metadata."""
    items: list = [
        html.A(
            run.shader_id,
            href=f"{_SHADERTOY_BASE}/{run.shader_id}",
            target="_blank",
            style={"fontWeight": "bold", "marginRight": "4px"},
        ),
        html.Span(
            f"  ·  target: {run.target_function}  ·  backend: {run.backend}"
            f"  ·  trials: {len(run.trials)}  ·  best: {run.best_trial_id}",
            style={"color": "#555"},
        ),
    ]
    if run.sweep_id and run.wandb_entity and run.wandb_project:
        sweep_url = f"{_WANDB_BASE}/{run.wandb_entity}/{run.wandb_project}/sweeps/{run.sweep_id}"
        items += [
            html.Span("  ·  ", style={"color": "#555"}),
            html.A(
                "W&B sweep ↗",
                href=sweep_url,
                target="_blank",
                style={"fontSize": "13px"},
            ),
        ]
    return items


# ---------------------------------------------------------------------------
# App builder
# ---------------------------------------------------------------------------


def build_app(output_dir: Path, default_run_dir: Path) -> Dash:
    run_options = _scan_runs(output_dir)
    default_value = str(default_run_dir)
    default_run = _get_run(default_value)

    columns, rows, base_styles = _build_table(default_run)
    initial_styles = _styles_with_selection(base_styles, None)

    app = Dash(__name__, title="Sweep dashboard")

    app.layout = html.Div(
        [
            # ── Selection state store ──────────────────────────────────────
            dcc.Store(id="selection-store", data=None),
            # ── Header: run dropdown + info ────────────────────────────────
            html.Div(
                [
                    dcc.Dropdown(
                        id="run-dropdown",
                        options=run_options,
                        value=default_value,
                        clearable=False,
                        style={"width": "440px", "fontSize": "13px", "flexShrink": 0},
                    ),
                    html.Div(
                        id="header-info",
                        children=_header_info_children(default_run),
                        style={
                            "marginLeft": "20px",
                            "alignSelf": "center",
                            "fontSize": "13px",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "10px 20px",
                    "background": "#f8f9fa",
                    "borderBottom": "1px solid #dee2e6",
                },
            ),
            # ── Trial table (full width) ───────────────────────────────────
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(
                                "Trials",
                                style={"fontWeight": "bold", "fontSize": "14px"},
                            ),
                            html.Button(
                                "Clear selection",
                                id="clear-btn",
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
                        id="trial-table",
                        columns=columns,
                        data=rows,
                        # No row_selectable — whole-row click via active_cell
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
                        style_data_conditional=initial_styles,
                        markdown_options={"link_target": "_blank"},
                    ),
                ],
                style={"padding": "12px 20px", "borderBottom": "1px solid #dee2e6"},
            ),
            # ── Charts + right image panel ─────────────────────────────────
            html.Div(
                [
                    # Left: tabbed charts
                    html.Div(
                        dcc.Tabs(
                            [
                                dcc.Tab(
                                    label="Evaluation",
                                    children=[
                                        dcc.Graph(
                                            id="eval-chart",
                                            figure=_make_eval_figure(default_run, None),
                                            config={"displayModeBar": True},
                                        )
                                    ],
                                ),
                                dcc.Tab(
                                    label="Training",
                                    children=[
                                        dcc.Graph(
                                            id="training-chart",
                                            figure=_make_training_figure(
                                                default_run, None
                                            ),
                                            config={"displayModeBar": True},
                                        )
                                    ],
                                ),
                            ]
                        ),
                        style={"flex": "1 1 0", "minWidth": 0},
                    ),
                    # Right: image panel
                    html.Div(
                        id="image-panel",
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
        style={"fontFamily": "sans-serif"},
    )

    # ── Callback: unified selection state ─────────────────────────────────
    # Handles active_cell clicks, run changes, and clear button in one place.

    @app.callback(
        Output("selection-store", "data"),
        Input("trial-table", "active_cell"),
        Input("run-dropdown", "value"),
        Input("clear-btn", "n_clicks"),
        State("selection-store", "data"),
    )
    def update_selection(active_cell, _run_dir, _n_clicks, current_row):
        triggered = ctx.triggered_id
        if triggered in (None, "run-dropdown", "clear-btn"):
            return None
        # active_cell clicked
        if active_cell is not None:
            return active_cell["row"]
        return current_row

    # ── Callback: run change → header + table columns/data ────────────────

    @app.callback(
        Output("header-info", "children"),
        Output("trial-table", "columns"),
        Output("trial-table", "data"),
        Input("run-dropdown", "value"),
    )
    def on_run_change(run_dir_str: str):
        run = _get_run(run_dir_str)
        cols, rows, _ = _build_table(run)
        return _header_info_children(run), cols, rows

    # ── Callback: selection or run change → charts + images + row highlight

    @app.callback(
        Output("eval-chart", "figure"),
        Output("training-chart", "figure"),
        Output("image-panel", "children"),
        Output("trial-table", "style_data_conditional"),
        Input("selection-store", "data"),
        Input("run-dropdown", "value"),
    )
    def on_selection_change(selected_row, run_dir_str: str):
        run = _get_run(run_dir_str)

        selected_id: str | None = None
        selected_trial: TrialData | None = None
        if selected_row is not None and 0 <= selected_row < len(run.trials):
            selected_trial = run.trials[selected_row]
            selected_id = selected_trial.trial_id

        _, _, base_styles = _build_table(run)
        styles = _styles_with_selection(base_styles, selected_row)

        return (
            _make_eval_figure(run, selected_id),
            _make_training_figure(run, selected_id),
            _image_panel_children(selected_trial),
            styles,
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep dashboard.")
    parser.add_argument(
        "run_path",
        help="Path to a specific run directory or the output/ directory "
        "(the latest run is selected by default).",
    )
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    run_path = Path(args.run_path)

    if (run_path / "summary.json").exists():
        output_dir = run_path.parent
        default_run_dir = run_path
    else:
        output_dir = run_path
        options = _scan_runs(output_dir)
        if not options:
            print(f"No valid runs found in {output_dir}", file=sys.stderr)
            sys.exit(1)
        default_run_dir = Path(options[0]["value"])

    print(f"Output dir : {output_dir}")
    print(f"Default run: {default_run_dir.name}")
    print("Pre-loading …")
    _get_run(str(default_run_dir))

    app = build_app(output_dir, default_run_dir)
    print(f"Serving at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
