"""Reference / inference / error-map image comparison for the inspector."""

from __future__ import annotations

from typing import Any

from dash import dcc, html

from ..images import (
    _compute_error_map_image,
    _encode_image,
    _render_stored_scalar_exr,
)
from ..theme import C_BORDER_LIGHT, C_TEXT_FAINT, C_TEXT_MUTED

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
