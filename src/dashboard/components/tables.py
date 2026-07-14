"""DataTable builders: the per-run trial table and the run-list index tables."""

from __future__ import annotations

from typing import Any, cast

from dash import dash_table

from plots.style import COLORS, fmt_objective_score, fmt_ratio, fmt_sci, fmt_val
from run_data import RunData, RunIndexData

from ..theme import _WANDB_BASE
from .formatting import (
    _fmt_duration,
    _fmt_status,
    _metric_short_label,
    _objective_cell,
)

# ── Trial table (single-run inspector) ─────────────────────────────────────


def _build_table(run: RunData) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (columns, rows, base_style_conditions) for the trial DataTable."""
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
            row[key] = fmt_val(trial.hparams.get(key))
        row["error_mean"] = fmt_sci(trial.error_mean)
        row["speedup"] = fmt_ratio(trial.speedup_ratio)
        row["objective"] = fmt_objective_score(trial.objective_score)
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


# ── Run-list index tables ──────────────────────────────────────────────────


def _run_row(run: RunIndexData) -> dict:
    is_success = (run.status or "").lower() in ("success", "succeeded")
    return {
        "run_path": str(run.run_dir),
        "copy_id": "⧉",
        "name": run.name or run.run_id,
        "run_id": run.run_id,
        "shader_id": run.shader_id,
        "target_function": run.target_function,
        "started_at": run.started_at_label,
        "experiment": run.experiment or "—",
        "total_duration_s": _fmt_duration(run.total_duration_s),
        "status": _fmt_status(run.status),
        "error": fmt_sci(run.error_mean) if is_success else "—",
        "speedup": fmt_ratio(run.speedup_ratio_mean) if is_success else "—",
        "objective": _objective_cell(run) if is_success else "—",
        "metric": _metric_short_label(run.metric_name) or "—",
        "backend": run.backend,
        "is_local": run.is_local,
    }


def _parse_sort_value(column_id: str, value: Any) -> Any:
    if value in (None, "", "—"):
        return None

    if column_id == "started_at":
        return value
    if column_id == "total_duration_s" and isinstance(value, str):
        return float(value.rstrip("s"))
    if column_id in {"error", "speedup"} and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return value


def _sort_rows(rows: list[dict], sort_by: list[dict]) -> list[dict]:
    sorted_rows = list(rows)
    for sort_spec in reversed(sort_by or []):
        column_id = sort_spec["column_id"]
        direction = sort_spec.get("direction", "asc")
        reverse = direction == "desc"

        present_rows = [
            row
            for row in sorted_rows
            if _parse_sort_value(column_id, row.get(column_id)) is not None
        ]
        missing_rows = [
            row
            for row in sorted_rows
            if _parse_sort_value(column_id, row.get(column_id)) is None
        ]
        present_rows.sort(
            key=lambda row: _parse_sort_value(column_id, row.get(column_id)),
            reverse=reverse,
        )
        sorted_rows = present_rows + missing_rows
    return sorted_rows


def _make_run_table(
    table_id: Any,
    rows: list[dict],
    *,
    experiment_meta: dict[str, dict[str, Any]] | None = None,
) -> dash_table.DataTable:
    tooltip_data: list[dict[str, Any]] = []
    for row in rows:
        cell_tips: dict[str, Any] = {}

        run_id = row.get("run_id")
        if run_id:
            cell_tips["name"] = {"value": f"run-id: `{run_id}`", "type": "markdown"}
            cell_tips["copy_id"] = {"value": "Copy run-id", "type": "text"}

        if experiment_meta:
            key = row.get("experiment")
            meta = experiment_meta.get(key) if key and key != "—" else None
            if meta and (meta.get("description") or meta.get("name")):
                header = meta.get("name") or key
                body = f"**{header}**"
                desc = meta.get("description")
                if desc:
                    body += f"\n\n{desc}"
                cell_tips["experiment"] = {"value": body, "type": "markdown"}

        tooltip_data.append(cell_tips)

    return dash_table.DataTable(
        id=table_id,
        columns=[
            {"name": "", "id": "copy_id"},
            {"name": "name", "id": "name"},
            {"name": "shader-id", "id": "shader_id"},
            {"name": "target-function", "id": "target_function"},
            {"name": "date + time", "id": "started_at"},
            {"name": "experiment", "id": "experiment"},
            {"name": "total duration", "id": "total_duration_s"},
            {"name": "status", "id": "status"},
            {"name": "error", "id": "error"},
            {"name": "speedup", "id": "speedup"},
            {"name": "objective", "id": "objective"},
            {"name": "metric", "id": "metric"},
            {"name": "backend", "id": "backend"},
        ],
        tooltip_data=tooltip_data or None,
        tooltip_duration=None,
        data=rows,
        active_cell=None,
        row_selectable="multi",
        selected_rows=[],
        sort_action="custom",
        sort_mode="multi",
        sort_by=[{"column_id": "started_at", "direction": "desc"}],
        style_table={
            "overflowX": "auto",
            "maxHeight": "360px",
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
            "padding": "4px 6px",
            "border": "1px solid #eee",
            "whiteSpace": "nowrap",
            "cursor": "pointer",
        },
        style_cell_conditional=[
            {
                "if": {"column_id": "copy_id"},
                "width": "26px",
                "minWidth": "26px",
                "maxWidth": "26px",
                "textAlign": "center",
                "padding": "4px 0",
            },
        ],
        style_data_conditional=cast(
            Any,
            [
                {
                    "if": {"filter_query": '{status} = "Error"'},
                    "backgroundColor": "#fff5f5",
                    "color": "#7f1d1d",
                },
                {
                    "if": {"filter_query": '{status} = "Succeeded"'},
                    "backgroundColor": "#f7fff7",
                },
                {
                    "if": {"filter_query": '{status} = "Constraint violated"'},
                    "backgroundColor": "#fffbeb",
                    "color": "#92400e",
                },
                {
                    "if": {"filter_query": '{status} = "Remote"'},
                    "backgroundColor": "#f0f9ff",
                    "color": "#0369a1",
                    "fontStyle": "italic",
                },
            ],
        ),
    )
