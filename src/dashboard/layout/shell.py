"""Top-level app layout: stores, global header, and the three view containers."""

from __future__ import annotations

from dash import dcc, html

from run_data import OutputIndexData

from ..components.run_list import _build_run_sections
from ..theme import (
    C_ACCENT,
    C_BG,
    C_BG_WHITE,
    C_BORDER,
    C_TEXT,
    C_TEXT_FAINT,
    _BACK_HIDDEN,
    _HDR_ACTIONS_SHOW,
    _HDR_LIST_SHOW,
    _HDR_RUN_HIDE,
)
from .detail import build_detail_view


def build_layout(
    index: OutputIndexData,
    initial_run_path: str | None,
    *,
    sync_available: bool,
) -> html.Div:
    return html.Div(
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
            # Per-run trial picks for the compare view: {"<run_idx>": "<trial_id>"}.
            # Empty ⇒ each run falls back to its best trial.
            dcc.Store(id="compare-trial-selection-store", data={}),
            # Edited per-column overlay labels: {"<col_idx>": "<name>"}; col 0 is
            # the reference. Empty ⇒ each column uses its default (run) name.
            dcc.Store(id="compare-names-store", data={}),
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
            # Compare-view video render state (mirrors video-render-store).
            dcc.Store(
                id="compare-video-render-store",
                data={"status": "idle", "video_path": None, "message": None},
            ),
            dcc.Interval(
                id="compare-video-poll-interval",
                interval=500,
                n_intervals=0,
                disabled=True,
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
                            # Transient confirmation for the run-list copy-id button.
                            html.Span(
                                id="copy-id-toast",
                                children="",
                                style={
                                    "color": C_ACCENT,
                                    "fontSize": "11px",
                                    "fontWeight": "600",
                                    "marginLeft": "12px",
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
                            _build_run_sections(index, sync_available=sync_available),
                            style={"padding": "16px 20px"},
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
            build_detail_view(),
            dcc.Interval(
                id="video-poll-interval",
                interval=500,
                n_intervals=0,
                disabled=True,
            ),
        ],
        style={"fontFamily": "sans-serif"},
    )
