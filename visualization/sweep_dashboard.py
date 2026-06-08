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


def _metric_label_for_run(run: RunData) -> str:
    """Display label for the configured error metric (e.g. 'MSE', 'FLIP', 'error')."""
    # Prefer the metric name recorded on any trial (set by new pipeline runs).
    for trial in run.trials:
        name = getattr(trial, "metric_name", None)
        if name:
            return name.split("_")[0].upper()
    # Fall back to the config field.
    metric = (run.config.get("evaluation") or {}).get("metric")
    if isinstance(metric, str) and metric:
        return metric.split("_")[0].upper()
    return "error"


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


def _srgb_to_linear(x: "np.ndarray") -> "np.ndarray":
    """Inverse sRGB EOTF — assumes input in [0, 1] float."""
    import numpy as np

    a = 0.055
    return np.where(x <= 0.04045, x / 12.92, ((x + a) / (1 + a)) ** 2.4).astype(
        np.float32
    )


def _linear_to_srgb(x: "np.ndarray") -> "np.ndarray":
    """sRGB OETF — input/output in [0, 1] float."""
    import numpy as np

    a = 0.055
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308, 12.92 * x, (1 + a) * np.power(x, 1 / 2.4) - a
    ).astype(np.float32)


def _load_image_linear(path: Path) -> "np.ndarray":
    """Load PNG or EXR as an (H, W, 3) float32 linear-RGB array.

    PNGs are de-gamma'd from sRGB to linear so error metrics are comparable
    against EXR (which is already linear).
    """
    import numpy as np

    if path.suffix.lower() == ".exr":
        import OpenEXR

        with OpenEXR.File(str(path), separate_channels=False) as f:
            channels = f.parts[0].channels
            if "RGBA" in channels:
                pixels = channels["RGBA"].pixels[:, :, :3]
            elif "RGB" in channels:
                pixels = channels["RGB"].pixels[:, :, :3]
            else:
                with OpenEXR.File(str(path), separate_channels=True) as fs:
                    cs = fs.parts[0].channels
                    pixels = np.stack(
                        [cs["R"].pixels, cs["G"].pixels, cs["B"].pixels], axis=2
                    )
        return pixels.astype(np.float32)

    from PIL import Image

    srgb = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return _srgb_to_linear(srgb)


def _encode_image(path: Path) -> str:
    """Encode an image at ``path`` as a base64 PNG data URL for the browser.

    PNG inputs are passed through verbatim. EXR inputs are sRGB-encoded and
    clipped to [0, 1] before being written as PNG bytes (browsers cannot
    display EXR natively). All bytes are held in memory; nothing is written
    to disk.
    """
    if path.suffix.lower() != ".exr":
        with open(path, "rb") as fh:
            return "data:image/png;base64," + base64.b64encode(fh.read()).decode()

    import io

    import numpy as np
    from PIL import Image

    linear = _load_image_linear(path)
    srgb_u8 = (_linear_to_srgb(linear) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(srgb_u8, "RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# Cache for rendered error-map PNGs keyed by
# ((ref_path, ref_mtime), (inf_path, inf_mtime), mode).
# Modes can be slow on CPU (FLIP ~1s @ 512px), so we keep results across UI toggles.
_ERROR_MAP_CACHE: dict[tuple, str] = {}
_STORED_FLIP_CACHE: dict[tuple, str] = {}


def _file_cache_key(path: Path) -> tuple[str, float]:
    try:
        return (str(path), path.stat().st_mtime)
    except OSError:
        return (str(path), 0.0)


def _apply_magma(scalar: "np.ndarray") -> "np.ndarray":
    """Apply matplotlib magma colormap to a [0,1] scalar map; return uint8 RGB.

    Falls back to grayscale when matplotlib is unavailable.
    """
    import numpy as np

    try:
        import matplotlib.cm as cm

        return (cm.magma(scalar)[:, :, :3] * 255).astype(np.uint8)
    except ImportError:
        gray = (scalar * 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=2)


def _scalar_to_base64_png(scalar: "np.ndarray") -> str:
    """Colormap a (H, W) [0,1] scalar array and return a base64 PNG data URL."""
    import io

    from PIL import Image

    rgb = _apply_magma(scalar)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _compute_error_scalar(
    ref: "np.ndarray", inf: "np.ndarray", mode: str
) -> "np.ndarray":
    """Return a (H, W) float32 scalar error map for ``mode`` ∈ {abs, sqr, flip}.

    ``ref`` and ``inf`` are (H, W, 3) linear-RGB float arrays in [0, 1].
    """
    import numpy as np

    if mode == "abs":
        return np.mean(np.abs(ref - inf), axis=2).astype(np.float32)
    if mode == "sqr":
        diff = ref - inf
        return np.mean(diff * diff, axis=2).astype(np.float32)
    if mode == "flip":
        import flip_evaluator

        # `inputsRGB=False` because both arrays are already linear RGB in [0, 1]
        # (we de-gamma sRGB PNGs in `_load_image_linear`). Skip magma — we apply
        # our own colormap downstream so all modes share the same look.
        scalar_map, _mean, _params = flip_evaluator.evaluate(
            np.ascontiguousarray(ref, dtype=np.float32),
            np.ascontiguousarray(inf, dtype=np.float32),
            "LDR",
            inputsRGB=False,
            applyMagma=False,
            computeMeanError=False,
        )
        scalar_map = np.asarray(scalar_map, dtype=np.float32)
        if scalar_map.ndim == 3 and scalar_map.shape[-1] == 1:
            scalar_map = scalar_map[..., 0]
        elif scalar_map.ndim == 3:
            scalar_map = scalar_map.mean(axis=-1)
        return scalar_map
    raise ValueError(f"Unknown error-map mode {mode!r}; expected abs/sqr/flip")


def _normalize_for_display(scalar: "np.ndarray", mode: str) -> "np.ndarray":
    """Map ``scalar`` into [0, 1] for colormapping.

    FLIP is already a perceptual scalar in [0, 1]; we use that range verbatim so
    magnitudes have meaning across runs. abs/sqr have no fixed scale and get
    normalised per-image by their own max.
    """
    import numpy as np

    if mode == "flip":
        return np.clip(scalar, 0.0, 1.0).astype(np.float32)
    max_v = float(scalar.max())
    if max_v <= 0.0:
        return scalar.astype(np.float32)
    return (scalar / max_v).astype(np.float32)


def _compute_error_map_image(
    ref_path: Path, inf_path: Path, mode: str = "abs"
) -> str | None:
    """Return a colormapped error image as a base64 PNG data URL.

    ``mode`` ∈ {"abs", "sqr", "flip"}. The result is cached per (paths × mtime × mode).
    Errors are computed in linear light; PNG inputs are de-gamma'd by the loader.
    """
    cache_key = (_file_cache_key(ref_path), _file_cache_key(inf_path), mode)
    cached = _ERROR_MAP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        ref = _load_image_linear(ref_path)
        inf = _load_image_linear(inf_path)
        if ref.shape != inf.shape:
            return None
        scalar = _compute_error_scalar(ref, inf, mode)
        normalized = _normalize_for_display(scalar, mode)
        png = _scalar_to_base64_png(normalized)
        _ERROR_MAP_CACHE[cache_key] = png
        return png
    except Exception:
        return None


def _render_stored_scalar_exr(exr_path: Path) -> str | None:
    """Render a 1-channel float EXR with magma colormap; return base64 PNG.

    Used to display the GPU FLIP error map saved by the pipeline at
    `image_trajectory_point`. Cached by (path × mtime).
    """
    cache_key = (_file_cache_key(exr_path),)
    cached = _STORED_FLIP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        import numpy as np
        import OpenEXR

        with OpenEXR.File(str(exr_path), separate_channels=True) as f:
            channels = f.parts[0].channels
            # Pipeline writes a Y-only (luminance) 1-channel EXR via slangpy.
            if "Y" in channels:
                pixels = channels["Y"].pixels
            elif "R" in channels:
                pixels = channels["R"].pixels
            else:
                # Fall back to first available channel.
                key = next(iter(channels))
                pixels = channels[key].pixels
        scalar = np.asarray(pixels, dtype=np.float32)
        if scalar.ndim == 3 and scalar.shape[-1] == 1:
            scalar = scalar[..., 0]
        normalized = _normalize_for_display(scalar, "flip")
        png = _scalar_to_base64_png(normalized)
        _STORED_FLIP_CACHE[cache_key] = png
        return png
    except Exception:
        return None


# Legacy alias kept for any external callers; new code should use the mode-aware version.
def _compute_error_image(ref_path: Path, inf_path: Path) -> str | None:
    return _compute_error_map_image(ref_path, inf_path, "abs")


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def _make_eval_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """2×2 grid: inference time (top-left), reference time (top-right), error (bottom-left)."""
    metric_label = _metric_label_for_run(run)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Inference time (ms)",
            "Reference render time (ms)",
            f"Correctness error ({metric_label})",
            "",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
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
            # (row, col) -> metric keys
            for row, col, mean_key, min_key, max_key in [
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
                        legendgroup=group,
                    ),
                    row=row,
                    col=col,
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
                    col=col,
                )

        ch = trial.correctness_history
        if ch:
            steps = [h["correctness/step"] for h in ch]
            # New entries use "correctness/error"; old runs used "correctness/mse".
            errors = [h.get("correctness/error", h.get("correctness/mse")) for h in ch]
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
    fig.update_yaxes(title_text=metric_label, type="log", row=2, col=1, **_ax)
    fig.update_xaxes(title_text="Trajectory step", row=2, col=1, **_ax)
    fig.update_xaxes(title_text="Trajectory step", row=2, col=2, **_ax)
    fig.update_xaxes(row=1, col=1, **_ax)
    fig.update_xaxes(row=1, col=2, **_ax)
    fig.update_yaxes(row=2, col=2, **_ax)
    fig.update_layout(
        height=560,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=30),
        uirevision=run.run_id,
    )
    return fig


def _make_training_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Side-by-side: training loss (left) and validation loss (right)."""
    loss_metric = next(
        (
            t.training_history.loss_metric
            for t in run.trials
            if t.training_history and t.training_history.has_data
        ),
        "L2Relative",
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=[
            f"Training loss  ({loss_metric})",
            f"Validation loss  ({loss_metric})",
        ],
        horizontal_spacing=0.06,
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
            go.Scatter(x=th.epochs, y=th.val_loss, name=label, **common), row=1, col=2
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

    _ax = dict(
        showline=True,
        linewidth=1,
        linecolor="#d1d5db",
        mirror=True,
        showgrid=True,
        gridcolor="#f0f0f0",
    )
    fig.update_yaxes(title_text="Loss", type="log", row=1, col=1, **_ax)
    fig.update_yaxes(row=1, col=2, **_ax)
    fig.update_xaxes(title_text="Epoch", row=1, col=1, **_ax)
    fig.update_xaxes(title_text="Epoch", row=1, col=2, **_ax)
    fig.update_layout(
        height=380,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=10, t=40, b=30),
        uirevision=run.run_id,
    )
    return fig


# Red used for infeasible constraint regions / markers.
_CONSTRAINT_RED = "#ef4444"
_CONSTRAINT_FILL = "rgba(239, 68, 68, 0.10)"


def _constraint_marker(status: str | None) -> str | None:
    """Marker symbol for a trial by status, or None to skip (no metrics).

    ``succeeded`` → circle, ``constraint_violated`` → x (drawn dimmed by the
    caller), ``error``/unknown → None.
    """
    if status == "constraint_violated":
        return "x"
    if status in (None, "error"):
        return None
    return "circle"


def _add_constraint_shapes(
    fig: go.Figure,
    *,
    speedup_min: float | None,
    error_max: float | None,
    score_min: float | None,
    score_objective: Any = None,
    x_min: float,
    x_max: float,
    y_lower: float,
    y_upper: float,
) -> None:
    """Draw red infeasible regions for the active constraints on a Pareto plot.

    The plot is error (x, log) vs speedup (y). ``speedup_min``/``error_max`` are
    straight line + shaded half-plane; ``score_min`` (single-objective) is the
    grid-evaluated ``score < score_min`` region of ``score_objective``.
    """
    if speedup_min is not None and speedup_min > y_lower:
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="y",
            x0=0,
            x1=1,
            y0=y_lower,
            y1=min(speedup_min, y_upper),
            fillcolor=_CONSTRAINT_FILL,
            line=dict(width=0),
            layer="below",
        )
        fig.add_hline(
            y=speedup_min, line_width=1.4, line_dash="dash", line_color=_CONSTRAINT_RED
        )

    if error_max is not None and error_max < x_max:
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=max(error_max, x_min),
            x1=x_max,
            y0=0,
            y1=1,
            fillcolor=_CONSTRAINT_FILL,
            line=dict(width=0),
            layer="below",
        )
        fig.add_vline(
            x=error_max, line_width=1.4, line_dash="dash", line_color=_CONSTRAINT_RED
        )

    if score_min is not None and score_objective is not None:
        import numpy as np

        try:
            xs = np.logspace(np.log10(max(x_min, 1e-12)), np.log10(x_max), 60)
            ys = np.linspace(y_lower, y_upper, 60)
            z = np.empty((len(ys), len(xs)), dtype=float)
            for i, sp in enumerate(ys):
                for j, err in enumerate(xs):
                    z[i, j] = float(score_objective.evaluate(float(err), float(sp)))
            fig.add_trace(
                go.Contour(
                    x=xs,
                    y=ys,
                    z=z,
                    contours=dict(
                        type="constraint", operation="<", value=float(score_min)
                    ),
                    fillcolor=_CONSTRAINT_FILL,
                    line=dict(color=_CONSTRAINT_RED, width=1.4),
                    showscale=False,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        except Exception:
            # Never let a plotting edge case break the figure.
            pass


def _score_objective_for_run(run: RunData) -> Any:
    """Build the scalar objective for a single-objective run, or None."""
    if (getattr(run, "objective_mode", None) or "").lower() == "multi":
        return None
    from loader import extract_objective_dict

    obj = extract_objective_dict(run.config)
    if not obj:
        return None
    try:
        from pipeline.objectives import build_objective

        return build_objective(
            str(obj.get("name") or "neg_error"), {"k": float(obj.get("k") or 50.0)}
        )
    except Exception:
        return None


def _make_pareto_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Scatter plot of error vs speedup ratio with Pareto frontier highlighted."""
    valid = [
        (trial, trial.error_mean, trial.speedup_ratio)
        for trial in run.trials
        if trial.error_mean is not None and trial.speedup_ratio is not None
    ]

    fig = go.Figure()

    if not valid:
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
            template="plotly_white",
            height=600,
            margin=dict(l=60, r=20, t=40, b=40),
        )
        return fig

    y_values = [speedup for _, _, speedup in valid]
    y_min = min(y_values)
    y_max = max(y_values)
    y_span = y_max - y_min
    y_pad = max(y_span * 0.05, y_max * 0.03, 0.05)
    y_lower = max(y_min - y_pad, 0.0)
    y_upper = y_max + y_pad

    x_values = [err for _, err, _ in valid]
    x_lo = min(x_values) * 0.8
    x_hi = max(x_values) * 1.25

    # Faint grey baseline at 1× (no speedup) — a reference, not a constraint.
    fig.add_hline(y=1.0, line_width=1.0, line_dash="dot", line_color="#cbd5e1")

    # Red infeasible regions for whatever constraints this run set.
    _add_constraint_shapes(
        fig,
        speedup_min=getattr(run, "speedup_min", None),
        error_max=getattr(run, "error_max", None),
        score_min=getattr(run, "score_min", None),
        score_objective=_score_objective_for_run(run),
        x_min=x_lo,
        x_max=x_hi,
        y_lower=y_lower,
        y_upper=y_upper,
    )

    metric_label = _metric_label_for_run(run)
    pareto_ids = set(getattr(run, "pareto_trial_ids", []) or [])

    for idx, trial in enumerate(run.trials):
        if trial.error_mean is None or trial.speedup_ratio is None:
            continue
        symbol = _constraint_marker(trial.status)
        if symbol is None:
            continue
        violated = trial.status == "constraint_violated"
        color = COLORS[idx % len(COLORS)]
        is_best = trial.trial_id == run.best_trial_id
        # Star the full Pareto frontier for MOBO runs (pareto_ids populated only
        # for multi-objective); single-objective falls back to the one best trial.
        is_starred = is_best or (trial.trial_id in pareto_ids)
        is_selected = selected_id is not None and trial.trial_id == selected_id
        base_opacity = (
            1.0 if (selected_id is None or is_selected or is_starred) else 0.2
        )
        opacity = base_opacity * (0.55 if violated else 1.0)
        marker_symbol = "star" if (is_starred and not violated) else symbol
        marker_color = "#9ca3af" if violated else color
        label = _trial_label(trial, run.varied_hparam_keys)
        status_note = "<br><b>constraint violated</b>" if violated else ""
        fig.add_trace(
            go.Scatter(
                x=[trial.error_mean],
                y=[trial.speedup_ratio],
                mode="markers",
                marker=dict(
                    symbol=marker_symbol,
                    size=18
                    if (is_starred and not violated)
                    else (12 if is_selected else 9),
                    color=marker_color,
                    line=dict(
                        color="gold" if (is_starred and not violated) else marker_color,
                        width=2 if (is_starred and not violated) else 0,
                    ),
                ),
                opacity=opacity,
                name=label,
                hovertemplate=(
                    f"{label}<br>{metric_label}={trial.error_mean:.3e}"
                    f"<br>speedup={trial.speedup_ratio:.3f}×{status_note}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # Pareto frontier line (minimise error, maximise speedup). Prefer the
    # backend-computed feasible frontier; else a greedy scan over feasible trials.
    if pareto_ids:
        front = [
            (t.error_mean, t.speedup_ratio)
            for t in run.trials
            if t.trial_id in pareto_ids
            and t.error_mean is not None
            and t.speedup_ratio is not None
        ]
        front.sort(key=lambda p: p[0])
        pareto_x = [e for e, _ in front]
        pareto_y = [s for _, s in front]
    else:
        feasible = sorted(
            ((err, sp) for tr, err, sp in valid if tr.status == "succeeded"),
            key=lambda x: x[0],
        )
        pareto_x, pareto_y = [], []
        max_speedup = float("-inf")
        for err, speedup in feasible:
            if speedup >= max_speedup:
                pareto_x.append(err)
                pareto_y.append(speedup)
                max_speedup = speedup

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
        xaxis={**_ax, "title": metric_label, "type": "log"},
        yaxis={**_ax, "title": "Speedup ratio", "range": [y_lower, y_upper]},
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=10, t=30, b=50),
        uirevision=run.run_id,
    )
    return fig


def _make_objective_figure(run: RunData, selected_id: str | None) -> go.Figure:
    """Scatter of objective score per trial with best-so-far frontier line."""
    fig = go.Figure()

    from loader import extract_objective_dict

    objective_dict = extract_objective_dict(run.config) or {
        "name": "neg_error",
        "k": 50.0,
    }
    objective_name = str(objective_dict.get("name") or "neg_error")

    # Legacy: "mse_mean" was a minimisation objective. All current objectives in
    # the registry are maximisation. We keep the alias readable but always treat
    # registered objectives as maximisation.
    is_minimize = objective_name in ("mse_mean",)

    scored_pairs = [
        (idx, trial)
        for idx, trial in enumerate(run.trials)
        if trial.objective_score is not None
    ]

    if not scored_pairs:
        fig.add_annotation(
            text="No objective score data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#888"),
        )
        fig.update_layout(
            template="plotly_white", height=380, margin=dict(l=50, r=10, t=40, b=30)
        )
        return fig

    # Build best-so-far line (running min or max over scored trials in index order).
    bsf_x: list[int] = []
    bsf_y: list[float] = []
    running_best: float | None = None
    for idx, trial in scored_pairs:
        s = trial.objective_score
        if (
            running_best is None
            or (is_minimize and s < running_best)
            or (not is_minimize and s > running_best)
        ):
            running_best = s
        bsf_x.append(idx)
        bsf_y.append(running_best)

    if len(bsf_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=bsf_x,
                y=bsf_y,
                mode="lines",
                line=dict(color="black", width=1.5, dash="dash"),
                name="Best so far",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    # score_min constraint is a simple horizontal line on the score axis.
    score_min = getattr(run, "score_min", None)
    if score_min is not None:
        fig.add_hline(
            y=float(score_min),
            line_width=1.4,
            line_dash="dash",
            line_color=_CONSTRAINT_RED,
            annotation_text=f"score ≥ {score_min:g}",
            annotation_position="top left",
            annotation_font=dict(size=10, color=_CONSTRAINT_RED),
        )

    # Scatter points — one per trial.
    for idx, trial in scored_pairs:
        violated = trial.status == "constraint_violated"
        color = COLORS[idx % len(COLORS)]
        is_best = trial.trial_id == run.best_trial_id
        is_selected = selected_id is not None and trial.trial_id == selected_id
        base_opacity = 1.0 if (selected_id is None or is_selected or is_best) else 0.2
        opacity = base_opacity * (0.55 if violated else 1.0)
        symbol = "x" if violated else ("star" if is_best else "circle")
        marker_color = "#9ca3af" if violated else color
        label = _trial_label(trial, run.varied_hparam_keys)
        err_str = f"{trial.error_mean:.3e}" if trial.error_mean is not None else "—"
        metric_short = _metric_label_for_run(run).lower()
        status_note = "<br><b>constraint violated</b>" if violated else ""
        fig.add_trace(
            go.Scatter(
                x=[idx],
                y=[trial.objective_score],
                mode="markers",
                marker=dict(
                    symbol=symbol,
                    size=16
                    if (is_best and not violated)
                    else (11 if is_selected else 8),
                    color=marker_color,
                    line=dict(
                        color="gold" if (is_best and not violated) else marker_color,
                        width=2 if (is_best and not violated) else 0,
                    ),
                ),
                opacity=opacity,
                name=label,
                hovertemplate=(
                    f"{label}<br>trial index={idx}"
                    f"<br>objective={trial.objective_score:.4g}"
                    f"<br>{metric_short}={err_str}{status_note}"
                    f"<extra></extra>"
                ),
                showlegend=False,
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
        xaxis={**_ax, "title": "Trial index", "tickmode": "linear", "dtick": 1},
        yaxis={**_ax, "title": objective_name.replace("_", " ")},
        legend=dict(orientation="h", y=-0.15),
        template="plotly_white",
        height=380,
        margin=dict(l=60, r=10, t=30, b=50),
        uirevision=run.run_id,
    )
    return fig


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------


def _fmt_objective_score(val: float | None) -> str:
    return "—" if val is None else f"{val:.4g}"


def _build_table(run: RunData) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (columns, rows, base_style_conditions) for the DataTable."""
    varied = run.varied_hparam_keys

    columns = [{"name": "trial_id", "id": "trial_id"}]
    for key in varied:
        columns.append({"name": key, "id": key})
    columns += [
        {"name": "error", "id": "error_mean"},
        {"name": "speedup", "id": "speedup"},
        {"name": "objective", "id": "objective"},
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

    pareto_ids = set(getattr(run, "pareto_trial_ids", []) or [])

    rows: list[dict] = []
    for trial in run.trials:
        on_front = trial.trial_id in pareto_ids
        # ★ marks Pareto-frontier membership (multi-objective); the selected
        # row's blue highlight layers on top without conflict.
        row: dict = {"trial_id": f"★ {trial.trial_id}" if on_front else trial.trial_id}
        for key in varied:
            row[key] = _fmt_val(trial.hparams.get(key))
        row["error_mean"] = _fmt_sci(trial.error_mean)
        row["speedup"] = _fmt_ratio(trial.speedup_ratio)
        row["objective"] = _fmt_objective_score(trial.objective_score)
        if trial.wandb_run_name and wandb_run_url_base:
            row["wb_name"] = (
                f"[↗ {trial.wandb_run_name}]({wandb_run_url_base}/{trial.trial_id})"
            )
        else:
            row["wb_name"] = trial.wandb_run_name or "—"
        row["status"] = trial.status
        rows.append(row)

    # Per-row color border, status colouring, and best-trial highlight.
    styles: list[dict] = []
    for idx, trial in enumerate(run.trials):
        color = COLORS[idx % len(COLORS)]
        styles.append({"if": {"row_index": idx}, "borderLeft": f"5px solid {color}"})
        if trial.status == "constraint_violated":
            styles.append({"if": {"row_index": idx}, "color": "#b42318"})
        elif trial.status == "error":
            styles.append({"if": {"row_index": idx}, "color": "#9ca3af"})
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

    if (
        trial.reference_image_path is not None
        and trial.inference_image_path is not None
    ):
        children.append(
            html.P(
                "Error (|ref − inf|)",
                style={
                    "fontWeight": "bold",
                    "margin": "8px 0 4px",
                    "fontSize": "12px",
                    "color": "#555",
                },
            )
        )
        error_src = _compute_error_image(
            trial.reference_image_path, trial.inference_image_path
        )
        if error_src is not None:
            children.append(
                html.Img(
                    src=error_src,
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
                    "(could not compute — PIL/numpy required)",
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
                                dcc.Tab(
                                    label="Pareto",
                                    children=[
                                        dcc.Graph(
                                            id="pareto-chart",
                                            figure=_make_pareto_figure(
                                                default_run, None
                                            ),
                                            config={"displayModeBar": True},
                                        )
                                    ],
                                ),
                                dcc.Tab(
                                    label="Objective",
                                    children=[
                                        dcc.Graph(
                                            id="objective-chart",
                                            figure=_make_objective_figure(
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
        Output("pareto-chart", "figure"),
        Output("objective-chart", "figure"),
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
            _make_pareto_figure(run, selected_id),
            _make_objective_figure(run, selected_id),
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
