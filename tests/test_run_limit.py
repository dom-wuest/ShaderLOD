"""Tests for the N-most-recent run limit and empty-suite hiding."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from run_data.index import _apply_run_limit
from run_data.models import RunIndexData, SuiteIndexData


def _run(run_id: str, suite_id: str | None, day: int) -> RunIndexData:
    return RunIndexData(
        run_id=run_id,
        run_dir=Path("output/runs") / run_id,
        shader_id="X",
        target_function="f",
        backend="mlp",
        started_at=datetime(2026, 1, day),
        total_duration_s=1.0,
        status="succeeded",
        error_mean=0.1,
        speedup_ratio_mean=1.0,
        best_trial_id="t",
        suite_id=suite_id,
    )


def _suite(suite_id: str, run_ids: list[str]) -> SuiteIndexData:
    return SuiteIndexData(
        suite_id=suite_id,
        suite_dir=Path("output/suites") / suite_id,
        name=suite_id,
        started_at=datetime(2026, 1, 1),
        duration_s=1.0,
        input_configs=[],
        total_planned_runs=len(run_ids),
        total_executed=len(run_ids),
        total_succeeded=len(run_ids),
        total_failed=0,
        run_ids=run_ids,
    )


def _sorted_newest_first(runs: list[RunIndexData]) -> list[RunIndexData]:
    return sorted(runs, key=lambda r: r.started_at or datetime.min, reverse=True)


def test_no_limit_keeps_all_but_drops_empty_suites() -> None:
    runs = _sorted_newest_first([_run("a", "s1", 3), _run("b", None, 2)])
    suites = [_suite("s1", ["a"]), _suite("empty", ["ghost"])]

    kept_runs, kept_suites = _apply_run_limit(runs, suites, max_runs=None)

    assert [r.run_id for r in kept_runs] == ["a", "b"]
    assert [s.suite_id for s in kept_suites] == ["s1"]  # empty suite hidden


def test_limit_not_exceeded_keeps_all() -> None:
    runs = _sorted_newest_first([_run("a", None, 2), _run("b", None, 1)])
    kept_runs, _ = _apply_run_limit(runs, [], max_runs=50)
    assert {r.run_id for r in kept_runs} == {"a", "b"}


def test_standalone_runs_are_truncated() -> None:
    runs = _sorted_newest_first(
        [_run("a", None, 3), _run("b", None, 2), _run("c", None, 1)]
    )
    kept_runs, _ = _apply_run_limit(runs, [], max_runs=2)
    # Newest two survive; oldest standalone is dropped.
    assert [r.run_id for r in kept_runs] == ["a", "b"]


def test_suite_is_rounded_up_when_cutoff_falls_inside_it() -> None:
    # Newest standalone run takes the only budget slot; the suite's first run is
    # past the cutoff, but because the suite gets touched its members are all
    # re-admitted (round up to the whole suite).
    runs = _sorted_newest_first(
        [
            _run("standalone", None, 5),  # day 5 (newest)
            _run("s_new", "s1", 4),
            _run("s_old", "s1", 3),
        ]
    )
    suite = _suite("s1", ["s_new", "s_old"])

    kept_runs, kept_suites = _apply_run_limit(runs, [suite], max_runs=2)

    kept_ids = {r.run_id for r in kept_runs}
    assert kept_ids == {"standalone", "s_new", "s_old"}  # suite kept whole
    assert [s.suite_id for s in kept_suites] == ["s1"]


def test_empty_suite_dropped_under_limit() -> None:
    runs = _sorted_newest_first([_run("a", "s1", 2)])
    suites = [_suite("s1", ["a"]), _suite("gone", ["not_loaded"])]
    _, kept_suites = _apply_run_limit(runs, suites, max_runs=10)
    assert [s.suite_id for s in kept_suites] == ["s1"]
