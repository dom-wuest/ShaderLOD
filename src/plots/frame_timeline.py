"""Per-frame iTime spike chart for a run's dataset collection."""

from __future__ import annotations

import plotly.graph_objects as go

from run_data import RunData

from .style import C_ACCENT_GREEN, C_BG_WHITE, C_TEXT_FAINT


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


def make_frame_timeline_figure(run: RunData) -> go.Figure:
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
