"""Run-list view: standalone runs, per-suite tables, detached/orphaned runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dash import html

from run_data import OutputIndexData

from ..theme import _action_button_style
from .formatting import _fmt_duration, _remote_badge
from .tables import _make_run_table, _run_row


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


def _build_run_sections(index: OutputIndexData, *, sync_available: bool) -> list:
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
            if sync_available and remote_count > 0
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


def _remote_run_placeholder(run_path: str, *, sync_available: bool) -> list:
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
    if not sync_available:
        children.append(
            html.Div(
                [download_btn],
                style={"display": "flex", "gap": "8px", "marginTop": "10px"},
            )
        )
    return children
