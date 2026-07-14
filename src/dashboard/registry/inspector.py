"""The inspector plot registry — edit this list to add/remove inspector tabs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import plotly.graph_objects as go

from plots import duration, evaluation, objective_score, pareto, training
from run_data import RunData, is_multi_objective

from .spec import PlotSpec, SubPlotSpec


def _has_training(run: RunData) -> bool:
    # Cheap flag computed at load time (no protobuf parse). The loss history
    # itself is parsed lazily when the Training tab is opened.
    return run.has_wandb_history


def _profiling_on(run: RunData) -> bool:
    return duration.cpu_profile_level(run) != "off"


def _profiling_fine(run: RunData) -> bool:
    return duration.cpu_profile_level(run) == "fine"


def _profiling_fine_mlp(run: RunData) -> bool:
    # The fine per-region breakdown (permutation / record_cmd / …) is specific to
    # train_model, so it only applies to the MLP backend. LUT/PySR show the
    # coarse top-level bar only, even at cpu_level="fine".
    return _profiling_fine(run) and (run.backend or "mlp").lower() == "mlp"


INSPECTOR_PLOTS: list[PlotSpec] = [
    PlotSpec("eval", "Evaluation", evaluation.make_eval_figure),
    PlotSpec(
        "training",
        "Training",
        training.make_training_figure,
        applies_to=_has_training,
        lazy=True,
    ),
    PlotSpec("pareto", "Pareto", pareto.make_pareto_figure),
    PlotSpec(
        "objective",
        "Objective",
        objective_score.make_objective_figure,
        applies_to=lambda r: not is_multi_objective(r),
    ),
    PlotSpec(
        "duration",
        "Duration",
        duration.make_duration_breakdown_figure,
        applies_to=_profiling_on,
        reacts_to_selection=False,
        lazy=True,
        graph_config={"displayModeBar": False},
        graph_style={"height": "160px"},
        subplots=(
            SubPlotSpec(
                "duration-fine-sum",
                lambda r, s: duration.make_training_cpu_breakdown_figure(
                    r, scope="sum"
                ),
                applies_to=_profiling_fine_mlp,
                graph_style={"height": "170px"},
            ),
            SubPlotSpec(
                "duration-fine-best",
                lambda r, s: duration.make_training_cpu_breakdown_figure(
                    r, scope="best"
                ),
                applies_to=_profiling_fine_mlp,
                graph_style={"height": "170px"},
            ),
        ),
    ),
]


@dataclass(frozen=True)
class _GraphEntry:
    """Flattened per-graph build info used by the inspector plot callback."""

    id: str
    build: Callable[[RunData, str | None], go.Figure]
    applies_to: Callable[[RunData], bool]
    reacts_to_selection: bool
    is_subplot: bool
    lazy: bool


def flatten_inspector_graphs() -> list[_GraphEntry]:
    """All graph ids (tabs + their subplots) in DOM order, with build info.

    Subplots inherit their parent's ``reacts_to_selection`` and ``lazy`` (the
    fine duration breakdowns, like the parent duration plot, are built on tab
    open only).
    """
    entries: list[_GraphEntry] = []
    for spec in INSPECTOR_PLOTS:
        entries.append(
            _GraphEntry(
                spec.id,
                spec.build,
                spec.applies_to,
                spec.reacts_to_selection,
                False,
                spec.lazy,
            )
        )
        for sub in spec.subplots:
            entries.append(
                _GraphEntry(
                    sub.id,
                    sub.build,
                    sub.applies_to,
                    spec.reacts_to_selection,
                    True,
                    spec.lazy,
                )
            )
    return entries


def tab_graph_ids() -> dict[str, list[str]]:
    """Map each tab id → the graph ids rendered inside it (tab + its subplots)."""
    return {
        spec.id: [spec.id, *(sub.id for sub in spec.subplots)]
        for spec in INSPECTOR_PLOTS
    }


def spec_by_id() -> dict[str, PlotSpec]:
    return {spec.id: spec for spec in INSPECTOR_PLOTS}
