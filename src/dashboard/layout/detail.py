"""Registry-driven detail (single-run inspector) view layout.

Every plot graph mounts with a pattern id ``{"type":"detail-plot","id":<id>}``
and every tab/subplot wrapper with ``{"type":"detail-plot-tab","id":<id>}`` so
that one figure callback and one tab-visibility callback drive them all.
"""

from __future__ import annotations

from dash import dash_table, dcc, html

from plots import placeholder_figure

from ..registry import INSPECTOR_PLOTS
from ..theme import C_BG_WHITE, C_BORDER, C_BORDER_LIGHT


def _build_plot_tabs() -> dcc.Tabs:
    tabs = []
    for spec in INSPECTOR_PLOTS:
        children: list = [
            dcc.Graph(
                id={"type": "detail-plot", "id": spec.id},
                figure=placeholder_figure("Select a run to inspect it here"),
                config=spec.graph_config,
                style=spec.graph_style or {},
            )
        ]
        for sub in spec.subplots:
            children.append(
                html.Div(
                    id={"type": "detail-plot-tab", "id": sub.id},
                    children=[
                        dcc.Graph(
                            id={"type": "detail-plot", "id": sub.id},
                            figure=placeholder_figure(""),
                            config={"displayModeBar": False},
                            style=sub.graph_style or {},
                        )
                    ],
                    style={"display": "none"},
                )
            )
        tabs.append(
            dcc.Tab(
                label=spec.label,
                value=spec.id,
                id={"type": "detail-plot-tab", "id": spec.id},
                children=children,
            )
        )
    # ``value`` (the active tab) drives lazy plot loading — see the inspector
    # figure callback. Default to the cheap, always-present Evaluation tab so
    # the W&B-backed Training/Duration plots aren't built on run-open.
    return dcc.Tabs(
        tabs,
        id="detail-plot-tabs",
        value="eval",
        vertical=True,
        style={"height": "100%"},
    )


def build_detail_view() -> html.Div:
    """The ``run-detail-view`` container (hidden until a run is opened)."""
    return html.Div(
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
                            figure=placeholder_figure("Select a run"),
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
            # Plots (collapsible, open by default) — built from the registry.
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
                    _build_plot_tabs(),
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
                                    "display": "inline-flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "padding": "7px 16px",
                                    "border": "1px solid #cfd4dc",
                                    "borderRadius": "999px",
                                    "background": "#fff",
                                    "fontSize": "13px",
                                    "fontWeight": "600",
                                    "color": "#1f2937",
                                    "cursor": "pointer",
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
    )
