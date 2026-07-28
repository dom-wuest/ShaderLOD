"""
Optimisation-trace logging shared by the AutoDiff samples.
==========================================================

Every sample in this directory runs the same shape of loop: render, compare
against a reference image, backpropagate to a handful of scene parameters, step.
This module records that loop and turns it into the three artefacts worth
keeping:

    <prefix>_history.csv      – one row per step: loss, params, error, gradients
    <prefix>_loss.png         – image-space loss over steps
    <prefix>_param_error.png  – parameter-space error over steps

Usage
-----
    trace = OptimizationTrace(
        param_names=["cx", "cy", "cz", "r"],
        true_params=[0.0, 0.0, 0.0, 1.0],
        eps_mse=1e-5,
        groups={"center": (0, 1, 2), "radius": (3,)},   # optional
    )
    for step in range(MAX_STEPS):
        loss, grads = ...                  # grads: one per parameter
        trace.record(step, loss, params, grads)
        params = params - lr * grads
    trace.write_all(output_dir)

Both plots exist because they answer different questions.  The loss says whether
the optimiser is making progress on the objective it was given; the parameter
error says whether that progress is going anywhere near the truth.  When those
two disagree — flat loss, rising parameter error — the objective is the problem,
not the optimiser, and only the second plot shows it.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Palette ───────────────────────────────────────────────────────────────────
# Fixed slot order, assigned by parameter index and never cycled — a parameter
# keeps its colour across both plots and across runs.  Validated for adjacent-pair
# colourblind separation as a line-chart palette; eight slots is the hard cap.
SERIES_COLORS = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
)

C_INK = "#0b0b0b"
C_MUTED = "#898781"
C_GRID = "#e1e0d9"
C_AXIS = "#c3c2b7"
C_SURFACE = "#fcfcfb"


# ── Chart chrome ──────────────────────────────────────────────────────────────


def _style_axes(ax) -> None:
    """Recessive hairline grid and axes; ticks in muted ink."""
    ax.set_facecolor(C_SURFACE)
    ax.grid(True, color=C_GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=C_MUTED, labelsize=9, length=0)


def _panel_title(ax, text: str) -> None:
    ax.set_title(text, color=C_INK, fontsize=12, loc="left", pad=12)


def _legend_on_title_row(ax, ncol: int) -> None:
    """Park the legend on the title row (the title is left-aligned, so the right
    half is free).  Inside the axes it would collide with the endpoint labels."""
    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=ncol,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        labelcolor=C_MUTED,
        columnspacing=1.4,
        handlelength=1.6,
    )


def _add_label_gutter(ax, frac: float = 0.10) -> None:
    """Widen the x-range so endpoint labels have room inside the axes.  With
    shared x-axes this must be called once for the whole figure, not per-axes."""
    x_lo, x_hi = ax.get_xlim()
    ax.set_xlim(x_lo, x_hi + frac * (x_hi - x_lo))


def _label_endpoints(
    ax, entries: list[tuple[float, float, str]], min_gap_px: float = 11.0
) -> None:
    """Direct-label the last point of every series, so identity is never
    colour-alone.  Labels wear muted ink, not the series colour — the line beside
    them carries identity.

    Series that converge to the same value would stack their labels on top of
    each other, so the labels are nudged apart in display space.  Call
    _add_label_gutter first so they stay inside the axes.
    """
    ax.figure.canvas.draw()  # finalise the transform before measuring

    placed = sorted(
        ((ax.transData.transform((x, y))[1], x, text) for x, y, text in entries),
        key=lambda e: e[0],
    )
    prev_y = -np.inf
    for disp_y, x, text in placed:
        disp_y = max(disp_y, prev_y + min_gap_px)
        prev_y = disp_y
        _, data_y = ax.transData.inverted().transform((0.0, disp_y))
        ax.annotate(
            text,
            xy=(x, data_y),
            xytext=(5, 0),
            textcoords="offset points",
            color=C_MUTED,
            fontsize=8,
            va="center",
        )


def _use_log_scale(values: Sequence[float], min_decades: float = 2.0) -> bool:
    """Log only pays for itself across several decades; below that it costs
    labelled ticks and reads worse than a linear axis."""
    positive = [v for v in values if v > 0.0]
    if len(positive) != len(values) or not positive:
        return False
    return max(positive) / min(positive) >= 10.0**min_decades


# ── Trace ─────────────────────────────────────────────────────────────────────


class OptimizationTrace:
    """Per-step record of an image-space optimisation, plus its CSV and plots."""

    def __init__(
        self,
        param_names: Sequence[str],
        true_params: Sequence[float],
        eps_mse: float | None = None,
        groups: dict[str, Sequence[int]] | None = None,
        param_unit: str = "",
    ) -> None:
        """
        param_names : label per parameter, in the order they appear in the
                      parameter and gradient vectors.
        true_params : ground truth the error is measured against.
        eps_mse     : convergence threshold, drawn on the loss plot if given.
        groups      : optional named index groups summarised as their own norm on
                      the aggregate panel, e.g. {"center": (0, 1, 2)}.  Only
                      worth using when a subset of the parameters means something
                      together — leave it out for a flat coefficient vector.
        param_unit  : appended to the y-axis label, e.g. "world units".
        """
        if len(param_names) > len(SERIES_COLORS):
            raise ValueError(
                f"{len(param_names)} parameters exceeds the {len(SERIES_COLORS)}-slot "
                "palette; plot them as small multiples instead of one axes."
            )
        if len(param_names) != len(true_params):
            raise ValueError("param_names and true_params must be the same length")

        self.param_names = list(param_names)
        self.true_params = np.asarray(true_params, dtype=np.float64).copy()
        self.eps_mse = eps_mse
        self.groups = dict(groups) if groups else {}
        self.param_unit = param_unit
        self.rows: list[dict] = []

    # ── Recording ─────────────────────────────────────────────────────────────

    def record(
        self,
        step: int,
        loss: float,
        params: Sequence[float],
        grads: Sequence[float],
    ) -> None:
        """Log one step.  Pass the parameters and gradients that produced `loss`,
        i.e. call this *before* applying the update.  Values are copied out
        immediately, so an in-place update afterwards is safe.
        """
        params = np.asarray(params, dtype=np.float64).ravel()
        grads = np.asarray(grads, dtype=np.float64).ravel()
        if params.size != self.true_params.size:
            raise ValueError(
                f"expected {self.true_params.size} parameters, got {params.size}"
            )
        if grads.size != self.true_params.size:
            raise ValueError(
                f"expected {self.true_params.size} gradients, got {grads.size}"
            )

        err = params - self.true_params
        row: dict[str, float] = {"step": int(step), "mse": float(loss)}
        for name, p in zip(self.param_names, params):
            row[f"param_{name}"] = float(p)
        for name, e in zip(self.param_names, err):
            row[f"err_{name}"] = float(e)
        row["err_norm"] = float(np.linalg.norm(err))
        for label, idx in self.groups.items():
            row[f"err_norm_{label}"] = float(np.linalg.norm(err[list(idx)]))
        for name, g in zip(self.param_names, grads):
            row[f"grad_{name}"] = float(g)
        row["grad_norm"] = float(np.linalg.norm(grads))
        self.rows.append(row)

    # ── Outputs ───────────────────────────────────────────────────────────────

    def write_csv(self, path: Path) -> None:
        if not self.rows:
            return
        with Path(path).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        print(f"  → {Path(path).name}  ({len(self.rows)} rows)")

    def plot_loss(self, path: Path) -> None:
        """Image-space loss over the optimisation — one series, so no legend box;
        the title names it."""
        steps = [row["step"] for row in self.rows]
        loss = [row["mse"] for row in self.rows]

        fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor=C_SURFACE)
        _style_axes(ax)
        ax.plot(steps, loss, color=SERIES_COLORS[0], linewidth=2.0)

        threshold = [self.eps_mse] if self.eps_mse else []
        if _use_log_scale(loss + threshold):
            ax.set_yscale("log")
        if self.eps_mse:
            ax.axhline(self.eps_mse, color=C_MUTED, linewidth=1.0, linestyle="--")
            ax.annotate(
                f"convergence threshold  {self.eps_mse:.0e}",
                xy=(steps[0], self.eps_mse),
                xytext=(0, 4),
                textcoords="offset points",
                color=C_MUTED,
                fontsize=8,
            )

        _panel_title(ax, "Image-space loss (per-pixel MSE vs. reference)")
        ax.set_xlabel("optimisation step", color=C_MUTED, fontsize=9)
        ax.set_ylabel("MSE", color=C_MUTED, fontsize=9)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  → {Path(path).name}")

    def plot_param_error(self, path: Path) -> None:
        """Parameter-space error, both ways at once:

        top    – signed per-parameter error, which keeps direction and exposes
                 degenerate parameter pairs that a norm hides;
        bottom – aggregated magnitudes, the one-line "how far off are we".

        A norm alone would throw away sign and which parameter is responsible; the
        per-parameter panel alone would not say whether the fit is improving
        overall.  They share an x-axis so both read against the same step.
        """
        steps = [row["step"] for row in self.rows]
        unit = f" [{self.param_unit}]" if self.param_unit else ""

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(7.5, 7.0), sharex=True, facecolor=C_SURFACE
        )
        fig.suptitle(
            "Parameter-space error vs. ground truth",
            color=C_INK,
            fontsize=13,
            x=0.013,
            ha="left",
        )

        # ── Per-parameter (signed) ────────────────────────────────────────────
        _style_axes(ax_top)
        endpoints = []
        for i, name in enumerate(self.param_names):
            values = [row[f"err_{name}"] for row in self.rows]
            ax_top.plot(
                steps, values, color=SERIES_COLORS[i], linewidth=2.0, label=name
            )
            endpoints.append((steps[-1], values[-1], name))

        ax_top.axhline(0.0, color=C_AXIS, linewidth=1.0)
        # Title stays short so the legend fits beside it even at eight series;
        # the sign convention lives on the axis label instead.
        _panel_title(ax_top, "Per parameter")
        ax_top.set_ylabel(
            f"signed error (estimate − truth){unit}", color=C_MUTED, fontsize=9
        )
        _legend_on_title_row(ax_top, ncol=len(self.param_names))

        # ── Aggregated magnitudes ─────────────────────────────────────────────
        _style_axes(ax_bot)
        aggregate: list[tuple[str, str]] = [("err_norm", "‖Δθ‖")]
        for label, idx in self.groups.items():
            bars = "‖" if len(tuple(idx)) > 1 else "|"
            aggregate.append((f"err_norm_{label}", f"{bars}Δ{label}{bars}"))

        endpoints_bot = []
        all_values: list[float] = []
        for i, (key, label) in enumerate(aggregate):
            values = [abs(row[key]) for row in self.rows]
            ax_bot.plot(
                steps, values, color=SERIES_COLORS[i], linewidth=2.0, label=label
            )
            endpoints_bot.append((steps[-1], values[-1], label))
            all_values.extend(values)

        if _use_log_scale(all_values):
            ax_bot.set_yscale("log")
        _panel_title(ax_bot, "Aggregated magnitudes")
        ax_bot.set_xlabel("optimisation step", color=C_MUTED, fontsize=9)
        ax_bot.set_ylabel(f"|error|{unit}", color=C_MUTED, fontsize=9)
        if len(aggregate) > 1:  # a single series needs no legend — the title names it
            _legend_on_title_row(ax_bot, ncol=len(aggregate))

        # Endpoint labels last: they measure the final transform, so the layout
        # and the y-scales have to be settled first.  x is shared, one gutter does both.
        fig.tight_layout()
        _add_label_gutter(ax_bot)
        _label_endpoints(ax_top, endpoints)
        _label_endpoints(ax_bot, endpoints_bot)

        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  → {Path(path).name}")

    def write_all(self, output_dir: Path, prefix: str = "optimize") -> None:
        """Write the CSV and both plots into output_dir."""
        if not self.rows:
            print("  (no steps recorded — nothing to write)")
            return
        output_dir = Path(output_dir)
        self.write_csv(output_dir / f"{prefix}_history.csv")
        self.plot_loss(output_dir / f"{prefix}_loss.png")
        self.plot_param_error(output_dir / f"{prefix}_param_error.png")
