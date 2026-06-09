"""Discover and index every run/suite under an output directory."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.objectives import build_objective

from .config import (
    extract_objective_dict,
    pick_trial_metric,
    read_constraints,
    resolve_run_status,
)
from .models import OutputIndexData, RunIndexData, SuiteIndexData

# Optional sync support (zero mandatory dependency — module may not be installed)
try:
    from sync.orchestrator import RunSyncOrchestrator  # type: ignore[import] # noqa: F401

    _SYNC_AVAILABLE = True
except ImportError:
    _SYNC_AVAILABLE = False
    RunSyncOrchestrator = None  # type: ignore[assignment,misc]


_RUN_TIMESTAMP_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2}|\d{8})_(?P<time>\d{6})")
_RUN_ID_RE = re.compile(
    r"^(?P<shader>[A-Za-z0-9]+)_(?P<target>.+?)_(?P<date>\d{4}-\d{2}-\d{2}|\d{8})_\d{6}_[A-Za-z0-9]+$"
)


def _parse_run_id(run_id: str) -> dict[str, str]:
    """Extract shader_id and target_function from a run folder name.

    Expected format: <shader_id>_<target_function>_<YYYY-MM-DD>_<HHMMSS>_<hash>
    The date component acts as an anchor so target functions with underscores work.
    """
    match = _RUN_ID_RE.match(run_id)
    if match is None:
        return {}
    return {
        "shader_id": match.group("shader"),
        "target_function": match.group("target"),
    }


def _parse_datetime(text: str | None) -> datetime | None:
    if not text:
        return None

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass

    match = _RUN_TIMESTAMP_RE.search(text)
    if match is None:
        return None

    date_part = match.group("date")
    time_part = match.group("time")
    for fmt in ("%Y-%m-%d_%H%M%S", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(f"{date_part}_{time_part}", fmt)
        except ValueError:
            continue
    return None


def _run_index_from_summary(run_dir: Path, summary: dict[str, Any]) -> RunIndexData:
    sweep = summary.get("sweep", {}) or {}
    trials = sweep.get("trials", []) or []

    # Read objective from config file (needed to pick the correct best trial).
    objective_name = "neg_error"
    objective_k = 50.0
    metric_name: str | None = None
    strategy: str | None = None
    objective_mode: str | None = None
    speedup_min: float | None = None
    error_max: float | None = None
    score_min: float | None = None
    optimizer_from_cfg: str | None = None
    for cfg_name in ("resolved_config.json", "config.json"):
        cfg_path = run_dir / cfg_name
        if cfg_path.exists():
            try:
                with open(cfg_path) as _f:
                    cfg = json.load(_f)
                objective_raw = extract_objective_dict(cfg)
                if objective_raw:
                    objective_name = str(objective_raw.get("name") or "neg_error")
                    objective_k = float(objective_raw.get("k") or 50.0)
                eval_cfg = cfg.get("evaluation") or {}
                if isinstance(eval_cfg.get("metric"), str):
                    metric_name = eval_cfg["metric"]
                hpo_cfg = cfg.get("hpo") or {}
                if isinstance(hpo_cfg.get("optimizer"), str):
                    optimizer_from_cfg = hpo_cfg["optimizer"]
                if isinstance(hpo_cfg.get("strategy"), str):
                    strategy = hpo_cfg["strategy"]
                obj_cfg = hpo_cfg.get("objective") or {}
                if isinstance(obj_cfg.get("mode"), str):
                    objective_mode = obj_cfg["mode"]
                speedup_min, error_max, score_min = read_constraints(hpo_cfg)
            except Exception:
                pass
            break

    # Find best trial using objective scores (compute when not stored).
    best_trial: dict[str, Any] | None = None
    best_score: float | None = None

    for trial in trials:
        if trial.get("status") != "succeeded":
            continue
        obj = pick_trial_metric(trial, "objective_score")
        if obj is None:
            error = pick_trial_metric(trial, "error")
            speedup = pick_trial_metric(trial, "speedup")
            if error is not None and speedup is not None:
                try:
                    obj = build_objective(objective_name, {"k": objective_k}).evaluate(
                        float(error), float(speedup)
                    )
                except Exception:
                    pass
        if obj is None:
            continue
        if best_score is None or obj > best_score:
            best_score = obj
            best_trial = trial

    # Fall back to the stored best_trial_id if objective computation failed.
    if best_trial is None:
        stored_best_id = sweep.get("best_trial_id")
        best_trial = next(
            (t for t in trials if t.get("trial_id") == stored_best_id), None
        )

    return RunIndexData(
        run_id=summary.get("run_id", run_dir.name),
        run_dir=run_dir,
        shader_id=summary.get("shader_id", "—"),
        target_function=summary.get("target_function", "—"),
        backend=summary.get("backend", "mlp"),
        started_at=_parse_datetime(run_dir.name),
        total_duration_s=summary.get("total_duration_s"),
        status=resolve_run_status(summary),
        error_mean=pick_trial_metric(best_trial, "error") if best_trial else None,
        speedup_ratio_mean=pick_trial_metric(best_trial, "speedup")
        if best_trial
        else None,
        best_trial_id=best_trial.get("trial_id") if best_trial else None,
        suite_id=summary.get("suite_id"),
        is_local=True,
        objective_name=objective_name,
        objective_k=objective_k,
        metric_name=metric_name,
        optimizer=optimizer_from_cfg or summary.get("optimizer"),
        strategy=strategy,
        objective_mode=objective_mode,
        speedup_min=speedup_min,
        error_max=error_max,
        score_min=score_min,
        name=summary.get("name"),
        experiment=summary.get("experiment"),
    )


def _run_index_from_remote(meta: Any, local_run_dir: Path) -> RunIndexData:
    """Build a lightweight RunIndexData for a remote-only run (not yet downloaded)."""
    run_id = meta.run_id
    started_at = _parse_datetime(run_id) or meta.last_modified
    parsed = _parse_run_id(run_id)
    return RunIndexData(
        run_id=run_id,
        run_dir=local_run_dir,
        shader_id=parsed.get("shader_id", "—"),
        target_function=parsed.get("target_function", "—"),
        backend="—",
        started_at=started_at,
        total_duration_s=None,
        status="remote",
        error_mean=None,
        speedup_ratio_mean=None,
        best_trial_id=None,
        suite_id=None,
        is_local=False,
    )


def _suite_index_from_summary(
    suite_dir: Path, summary: dict[str, Any]
) -> SuiteIndexData:
    # Prefer the explicit run_ids list; fall back to extracting from runs[].
    run_ids = list(summary.get("run_ids") or [])
    if not run_ids:
        run_ids = [
            run.get("run_id")
            for run in summary.get("runs", [])
            if isinstance(run, dict) and run.get("run_id")
        ]

    experiments = summary.get("experiments")
    if not isinstance(experiments, dict):
        # Fallback: the experiments block lives in suite_status.json on older
        # suites that ran before the suite_summary.json embedding was added.
        status_path = suite_dir / "suite_status.json"
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(status.get("experiments"), dict):
                    experiments = status["experiments"]
            except Exception:
                pass
    if not isinstance(experiments, dict):
        experiments = {}

    return SuiteIndexData(
        suite_id=summary.get("suite_id", suite_dir.name),
        suite_dir=suite_dir,
        name=summary.get("name", suite_dir.name),
        started_at=_parse_datetime(summary.get("started_at") or suite_dir.name),
        duration_s=summary.get("duration_s"),
        input_configs=list(summary.get("input_configs", []) or []),
        total_planned_runs=int(summary.get("total_planned_runs", 0)),
        total_executed=int(summary.get("total_executed", 0)),
        total_succeeded=int(summary.get("total_succeeded", 0)),
        total_failed=int(summary.get("total_failed", 0)),
        run_ids=run_ids,
        experiments=experiments,
    )


def _apply_run_limit(
    runs: list[RunIndexData],
    suites: list[SuiteIndexData],
    max_runs: int | None,
) -> tuple[list[RunIndexData], list[SuiteIndexData]]:
    """Keep the ``max_runs`` most recent runs, rounding up to whole suites.

    ``runs`` is expected newest-first. Once any run of a suite is admitted
    before the cutoff, every other run of that suite is re-admitted regardless
    of where it sorts — so a suite is never shown half-truncated. Standalone
    runs (``suite_id is None``) are simply truncated at the cutoff.

    Suites that end up with no kept runs are dropped (also drops suites whose
    runs failed to load when no limit is active).
    """
    if max_runs is None or len(runs) <= max_runs:
        kept = list(runs)
        kept_ids = {r.run_id for r in runs}
    else:
        kept = []
        kept_ids = set()
        touched_suites: set[str] = set()
        for run in runs:  # newest-first
            if len(kept) < max_runs:
                kept.append(run)
                kept_ids.add(run.run_id)
                if run.suite_id is not None:
                    touched_suites.add(run.suite_id)
            elif run.suite_id is not None and run.suite_id in touched_suites:
                # Re-admit the rest of a suite we already started keeping.
                kept.append(run)
                kept_ids.add(run.run_id)

    kept_suites = [s for s in suites if any(rid in kept_ids for rid in s.run_ids)]
    return kept, kept_suites


def load_output_index(
    output_dir: str | Path,
    orchestrator: Any = None,  # RunSyncOrchestrator | None
    max_runs: int | None = 50,
) -> OutputIndexData:
    """Discover every run summary under an output directory.

    Scans ``output_dir/runs/`` for run summaries and ``output_dir/suites/``
    for suite manifests.  If *orchestrator* is provided, remote-only runs from
    B2 are merged into the index with ``is_local=False``.

    ``max_runs`` limits the index to the N most recent runs (by date), rounding
    up to keep whole suites intact, and hides suites with no kept runs. Pass
    ``None`` to disable the limit.
    """
    output_dir = Path(output_dir)
    runs_dir = output_dir / "runs"
    suites_dir = output_dir / "suites"

    # ── Sync remote suite manifests at startup ────────────────────────────────
    # Suite manifests are small JSON files; syncing them ensures remote runs can
    # be associated with their suites and won't appear as orphaned on startup.
    if orchestrator is not None:
        try:
            remote_suites = orchestrator.list_remote_suites()
            for remote_suite in remote_suites:
                local_manifest = (
                    suites_dir / remote_suite.suite_id / "suite_summary.json"
                )
                if not local_manifest.exists():
                    try:
                        orchestrator.ensure_suite_local(remote_suite.suite_id)
                    except Exception:
                        pass
                elif remote_suite.last_modified is not None:
                    local_mtime = datetime.fromtimestamp(
                        local_manifest.stat().st_mtime, tz=timezone.utc
                    )
                    if remote_suite.last_modified > local_mtime:
                        try:
                            orchestrator.refresh_suite_local(remote_suite.suite_id)
                        except Exception:
                            pass
        except Exception:
            pass

    # ── Suites ───────────────────────────────────────────────────────────────
    suites: list[SuiteIndexData] = []
    suite_by_run_id: dict[str, str] = {}

    if suites_dir.exists():
        for suite_dir in sorted(suites_dir.iterdir()):
            if not suite_dir.is_dir():
                continue
            suite_summary_path = suite_dir / "suite_summary.json"
            if not suite_summary_path.exists():
                continue
            try:
                with open(suite_summary_path) as f:
                    summary = json.load(f)
                suite = _suite_index_from_summary(suite_dir, summary)
                suites.append(suite)
                for run_id in suite.run_ids:
                    suite_by_run_id.setdefault(run_id, suite.suite_id)
            except Exception:
                pass

    # ── Local runs ───────────────────────────────────────────────────────────
    runs: list[RunIndexData] = []
    local_run_ids: set[str] = set()

    if runs_dir.exists():
        for summary_path in sorted(runs_dir.glob("*/summary.json")):
            run_dir = summary_path.parent
            # Skip nested summaries (e.g. sweep/trials/trial_X/summary.json)
            if run_dir.parent != runs_dir:
                continue
            try:
                with open(summary_path) as f:
                    summary = json.load(f)
                run = _run_index_from_summary(run_dir, summary)
                run.suite_id = suite_by_run_id.get(run.run_id, run.suite_id)
                runs.append(run)
                local_run_ids.add(run.run_id)
            except Exception:
                pass

    # ── Remote-only runs ─────────────────────────────────────────────────────
    if orchestrator is not None:
        try:
            remote_metas = orchestrator.list_remote_runs()
        except Exception:
            remote_metas = []

        for meta in remote_metas:
            if meta.run_id in local_run_ids:
                continue  # already have it locally
            remote_entry = _run_index_from_remote(meta, runs_dir / meta.run_id)
            remote_entry.suite_id = suite_by_run_id.get(meta.run_id)
            runs.append(remote_entry)

    # ── Sort ─────────────────────────────────────────────────────────────────
    runs.sort(
        key=lambda run: (
            run.started_at is None,
            run.started_at or datetime.min,
            run.run_id,
        ),
        reverse=True,
    )
    suites.sort(
        key=lambda suite: (
            suite.started_at is None,
            suite.started_at or datetime.min,
            suite.suite_id,
        ),
        reverse=True,
    )

    # ── Limit to N most recent (rounding up to whole suites) + hide empties ───
    runs, suites = _apply_run_limit(runs, suites, max_runs)

    standalone_runs = [run for run in runs if run.suite_id is None]
    run_by_id = {run.run_id: run for run in runs}
    return OutputIndexData(
        output_dir=output_dir,
        suites=suites,
        runs=runs,
        standalone_runs=standalone_runs,
        run_by_id=run_by_id,
    )
