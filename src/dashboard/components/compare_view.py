"""Multi-run comparison view: config diff, metric grid, image grid, plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dash import dcc, html

from plots.compare import (
    compare_run_color,
    make_compare_eval_figure,
    make_compare_pareto_figure,
    shared_constraints,
)
from plots.style import fmt_ratio, fmt_sci
from run_data import (
    RunData,
    best_trial_of,
    extract_objective_dict,
    resolve_trial,
    run_label,
    score_objective,
)

from overlay import compose_comparison_grid, draw_label, load_overlay_style

from ..images import (
    _error_map_rgb_and_value,
    _load_image_linear,
    _pil_to_data_url,
    encode_image_with_label,
    labeled_image,
)
from ..state import get_run
from ..theme import (
    C_BG_WHITE,
    C_BORDER,
    C_BORDER_LIGHT,
    C_TEXT,
    C_TEXT_FAINT,
    C_TEXT_MUTED,
)
from .formatting import _fmt_scalar
from .image_panel import _ERROR_MODE_LABELS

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


def _is_ignored_config_key(key: str) -> bool:
    for p in _COMPARE_IGNORE_KEYS:
        if key == p or key.startswith(p + ".") or key.endswith("." + p):
            return True
    return False


# Key prefixes that should only be compared within a subset of runs (by backend).
_BACKEND_SCOPED_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("optimization.model_defaults.", ("mlp",)),  # legacy schema
    ("optimization.lut_defaults.", ("lut",)),  # legacy schema
    ("model.mlp.", ("mlp",)),
    ("model.lut.", ("lut",)),
)

# Prefixes compared *within each backend group separately* — the key is included
# if it differs within at least one group.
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
    """Return [(key, [values_per_run])] for keys whose values differ across runs."""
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


def _references_match(runs: list[RunData]) -> tuple[bool, list[str]]:
    """Compare each run's reference image pixel-wise against run[0] (linear light)."""
    import numpy as np

    refs: list[tuple[str, Any]] = []
    for r in runs:
        bt = best_trial_of(r)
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


# Shared grid template & helpers — keep config diff, metric grid, image grid aligned.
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
                [_run_color_chip(compare_run_color(i)), run_label(r)],
                style={
                    "fontSize": "11px",
                    "color": C_TEXT,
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
                    "borderBottom": "1px solid #f1f5f9",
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
                        "borderBottom": "1px solid #f1f5f9",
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
    runs: list[RunData],
    selected_idx: int | None = None,
    selected_trials: dict | None = None,
) -> list:
    """Grid of per-run metrics for each run's selected (else best) trial.

    Click a cell to highlight that run; ``selected_trials`` maps ``"<run_idx>"`` →
    trial_id picked from the Pareto plot.
    """
    backends = [(r.backend or "").lower() for r in runs]
    has_mlp = any(b == "mlp" for b in backends)
    has_lut = any(b == "lut" for b in backends)

    def _cell(i: int, text: str, metric: str) -> html.Button:
        color = compare_run_color(i)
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
            cells.append(_cell(i, value_fn(i, r), metric))
        return _compare_grid_row(cells, margin_bottom="6px")

    def _best_speedup(i: int, r: RunData) -> str:
        bt = resolve_trial(r, i, selected_trials)
        return fmt_ratio(bt.speedup_ratio) if bt else "—"

    def _best_error(i: int, r: RunData) -> str:
        bt = resolve_trial(r, i, selected_trials)
        return fmt_sci(bt.error_mean) if bt else "—"

    def _best_hparam(
        backend: str, model_key: str, defaults_key: str, field: str, fmt: Any
    ):
        """Return the selected trial's value for ``field`` — hparams override defaults."""

        def _read(i: int, r: RunData) -> str:
            if (r.backend or "").lower() != backend:
                return "—"
            bt = resolve_trial(r, i, selected_trials)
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


# Short metric names burned into each error image.
_ERROR_VALUE_LABELS: dict[str, str] = {"abs": "MAE", "sqr": "MSE", "flip": "FLIP"}


def _truncate_label(text: str, max_chars: int) -> str:
    if max_chars and len(text) > max_chars:
        return text[: max(1, max_chars - 1)].rstrip() + "…"
    return text


def _default_panel_name(col: int, runs: list[RunData], style) -> str:
    """Default editable label for grid column ``col`` (0 = reference)."""
    if col == 0:
        return "Reference"
    return _truncate_label(run_label(runs[col - 1]), style.max_label_chars)


def _panel_overlay_label(
    col: int,
    runs: list[RunData],
    names: dict | None,
    style,
    selected_trials: dict | None,
) -> str:
    """Burned-in top-row label: the name, plus speedup for inference panels."""
    name = (names or {}).get(str(col)) or _default_panel_name(col, runs, style)
    if col == 0:
        return name
    bt = resolve_trial(runs[col - 1], col - 1, selected_trials)
    speedup = bt.speedup_ratio if bt else None
    if speedup is None:
        return name
    return f"{name}{style.speedup_sep}{fmt_ratio(speedup)}{style.speedup_suffix}"


def _error_overlay_label(value: float | None, mode: str) -> str:
    """Burned-in error label, e.g. ``FLIP 0.1274`` or ``MSE 1.234e-03``."""
    label = _ERROR_VALUE_LABELS.get(mode, "Error")
    if value is None:
        return f"{label} —"
    if mode == "flip":
        return f"{label} {value:.4f}"
    return f"{label} {fmt_sci(value)}"


def _compare_label_input_row(runs: list[RunData], style) -> html.Div:
    """Editable per-column label inputs (reference + each run), built once."""
    cells = []
    for col in range(len(runs) + 1):
        cells.append(
            dcc.Input(
                id={"type": "compare-name-input", "col": col},
                value=_default_panel_name(col, runs, style),
                type="text",
                debounce=True,
                placeholder="Reference" if col == 0 else "label",
                style={
                    "width": "100%",
                    "boxSizing": "border-box",
                    "fontSize": "11px",
                    "padding": "3px 6px",
                    "border": f"1px solid {C_BORDER}",
                    "borderRadius": "4px",
                },
            )
        )
    return _compare_grid_row(cells, margin_bottom="8px")


def _compare_image_grid(
    runs: list[RunData],
    *,
    mode: str = "flip",
    selected_trials: dict | None = None,
    names: dict | None = None,
) -> Any:
    ok, differing = _references_match(runs)
    if not ok:
        return _compare_error_block(
            "Reference images differ between runs — cannot show image comparison.",
            "Runs that diverge from the first run's reference: " + ", ".join(differing),
        )
    if mode not in _ERROR_MODE_LABELS:
        mode = "flip"
    style = load_overlay_style()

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

    # Row 1: reference (run 0's selected trial), then inference image per run.
    base_bt = resolve_trial(runs[0], 0, selected_trials)
    ref_src = (
        encode_image_with_label(
            base_bt.reference_image_path,
            _panel_overlay_label(0, runs, names, style, selected_trials),
            style,
        )
        if (base_bt and base_bt.reference_image_path)
        else None
    )

    inf_cells = [_img_cell(ref_src)]
    err_cells: list[Any] = [html.Div()]  # blank slot under the reference

    for idx, r in enumerate(runs):
        bt = resolve_trial(r, idx, selected_trials)
        inf_src = (
            encode_image_with_label(
                bt.inference_image_path,
                _panel_overlay_label(idx + 1, runs, names, style, selected_trials),
                style,
            )
            if (bt and bt.inference_image_path)
            else None
        )
        err_src = None
        if bt and bt.reference_image_path and bt.inference_image_path:
            err_img, err_value = _error_map_rgb_and_value(
                bt.reference_image_path, bt.inference_image_path, mode
            )
            if err_img is not None:
                label = _error_overlay_label(err_value, mode)
                err_src = _pil_to_data_url(draw_label(err_img, label, style))
        inf_cells.append(_img_cell(inf_src))
        err_cells.append(_img_cell(err_src))

    return html.Div(
        [
            _compare_grid_row(inf_cells, margin_bottom="6px"),
            _compare_grid_row(err_cells, margin_bottom="0"),
        ]
    )


def build_comparison_png(
    runs: list[RunData],
    *,
    mode: str = "flip",
    selected_trials: dict | None = None,
    names: dict | None = None,
) -> bytes | None:
    """Compose the labeled comparison grid (same as the live view) as PNG bytes.

    Returns ``None`` if references differ or the reference image is missing.
    """
    ok, _differing = _references_match(runs)
    if not ok:
        return None
    if mode not in _ERROR_MODE_LABELS:
        mode = "flip"
    style = load_overlay_style()

    base_bt = resolve_trial(runs[0], 0, selected_trials)
    if not (base_bt and base_bt.reference_image_path):
        return None

    top_row: list = [
        labeled_image(
            base_bt.reference_image_path,
            _panel_overlay_label(0, runs, names, style, selected_trials),
            style,
        )
    ]
    err_row: list = [None]  # blank slot under the reference

    for idx, r in enumerate(runs):
        bt = resolve_trial(r, idx, selected_trials)
        inf_img = (
            labeled_image(
                bt.inference_image_path,
                _panel_overlay_label(idx + 1, runs, names, style, selected_trials),
                style,
            )
            if (bt and bt.inference_image_path)
            else None
        )
        err_img = None
        if bt and bt.reference_image_path and bt.inference_image_path:
            raw, value = _error_map_rgb_and_value(
                bt.reference_image_path, bt.inference_image_path, mode
            )
            if raw is not None:
                err_img = draw_label(raw, _error_overlay_label(value, mode), style)
        top_row.append(inf_img)
        err_row.append(err_img)

    import io

    grid = compose_comparison_grid([top_row, err_row], style)
    buf = io.BytesIO()
    grid.save(buf, format="PNG")
    return buf.getvalue()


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

    runs = [get_run(p) for p in run_paths]

    # Validate same shader + target_function.
    shader_target = {(r.shader_id, r.target_function) for r in runs}
    if len(shader_target) > 1:
        detail = "; ".join(
            f"{run_label(r)}: ({r.shader_id}, {r.target_function})" for r in runs
        )
        return [
            _compare_error_block(
                "Cannot compare runs with different shaders or target functions.",
                detail,
            )
        ]

    # Objective consistency check — pareto still renders, but with a warning note.
    objectives = []
    for r in runs:
        obj = extract_objective_dict(r.config) or {}
        objectives.append((obj.get("name"), obj.get("k")))
    objectives_consistent = len(set(objectives)) <= 1

    overlay_style = load_overlay_style()

    section_style: dict = {
        "padding": "12px 16px",
        "borderBottom": f"1px solid {C_BORDER}",
        "background": C_BG_WHITE,
    }

    config_section = html.Div(
        [
            html.Div(
                "Config diff",
                style={"fontWeight": "700", "fontSize": "13px", "marginBottom": "8px"},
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
                        "Per-run metrics (selected trial)",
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
                        "Images (reference + each run's selected trial)",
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
                    html.Button(
                        "Export PNG",
                        id="compare-export-btn",
                        n_clicks=0,
                        title="Download the labeled comparison grid as a PNG",
                        style={
                            "marginLeft": "auto",
                            "fontSize": "11px",
                            "padding": "3px 10px",
                            "cursor": "pointer",
                            "border": f"1px solid {C_BORDER}",
                            "borderRadius": "4px",
                            "background": C_BG_WHITE,
                        },
                    ),
                    dcc.Download(id="compare-export-download"),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "marginBottom": "8px",
                },
            ),
            _compare_label_input_row(runs, overlay_style),
            html.Div(
                id="compare-image-grid", children=_compare_image_grid(runs, mode="flip")
            ),
        ],
        style=section_style,
    )

    video_section = html.Div(
        [
            html.Div(
                "Comparison video",
                style={"fontWeight": "700", "fontSize": "13px", "marginBottom": "8px"},
            ),
            html.Div(
                [
                    html.Span(
                        "Steps multiplier:",
                        style={"fontSize": "11px", "color": C_TEXT_MUTED},
                    ),
                    dcc.Input(
                        id="compare-video-multiplier",
                        type="number",
                        value=1,
                        min=1,
                        step=1,
                        style={
                            "width": "56px",
                            "fontSize": "11px",
                            "padding": "3px 6px",
                            "border": f"1px solid {C_BORDER}",
                            "borderRadius": "4px",
                        },
                    ),
                    html.Span(
                        "FPS:",
                        style={
                            "fontSize": "11px",
                            "color": C_TEXT_MUTED,
                            "marginLeft": "8px",
                        },
                    ),
                    dcc.Input(
                        id="compare-video-fps",
                        type="number",
                        value=15,
                        min=1,
                        step=1,
                        style={
                            "width": "56px",
                            "fontSize": "11px",
                            "padding": "3px 6px",
                            "border": f"1px solid {C_BORDER}",
                            "borderRadius": "4px",
                        },
                    ),
                    dcc.Checklist(
                        id="compare-video-srgb",
                        options=[{"label": " Color-correct (sRGB)", "value": "srgb"}],
                        value=["srgb"],
                        inputStyle={"marginRight": "4px"},
                        labelStyle={"fontSize": "11px", "cursor": "pointer"},
                        style={"marginLeft": "8px"},
                    ),
                    html.Button(
                        "Render video",
                        id="compare-render-video-btn",
                        n_clicks=0,
                        style={
                            "marginLeft": "8px",
                            "fontSize": "11px",
                            "padding": "4px 12px",
                            "cursor": "pointer",
                            "border": f"1px solid {C_BORDER}",
                            "borderRadius": "4px",
                            "background": C_BG_WHITE,
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "gap": "6px",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                "Renders along the evaluation trajectory using the selected error "
                "metric and the labels above. Render durations (ms) come from each "
                "run's eval_report.json; a multiplier > 1 adds interpolated frames "
                "and holds each measurement until the next real evaluation step.",
                style={
                    "fontSize": "11px",
                    "color": C_TEXT_MUTED,
                    "marginBottom": "8px",
                    "lineHeight": "1.4",
                },
            ),
            html.Div(id="compare-video-section-content", children=[]),
        ],
        style=section_style,
    )

    eval_tab_children = [
        dcc.Graph(
            id={"type": "compare-plot", "id": "compare-eval"},
            figure=make_compare_eval_figure(runs, None),
            config={"displayModeBar": True},
        )
    ]

    pareto_tab_children: list = [
        html.Div(
            "Click a trial point to use it for the images, metrics and evaluation "
            "plots. Click it again to revert to the best trial.",
            style={
                "fontSize": "11px",
                "color": C_TEXT_MUTED,
                "padding": "6px 12px 0",
            },
        )
    ]
    if not objectives_consistent:
        obj_detail = "; ".join(
            f"{run_label(r)}: {obj}" for r, obj in zip(runs, objectives)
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
            id={"type": "compare-plot", "id": "compare-pareto"},
            figure=make_compare_pareto_figure(runs, None),
            config={"displayModeBar": True},
        )
    )

    plots_section = html.Div(
        [
            html.Div(
                "Plots",
                style={"fontWeight": "700", "fontSize": "13px", "padding": "8px 16px"},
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

    return [
        config_section,
        metrics_section,
        image_section,
        video_section,
        plots_section,
    ]
