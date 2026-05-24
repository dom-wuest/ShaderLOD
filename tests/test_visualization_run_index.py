from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "visualization"))

from loader import load_output_index, load_run  # type: ignore[import-not-found]
from run_index_dashboard import _signature_details  # type: ignore[import-not-found]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_run_summary(
    *,
    run_id: str,
    shader_id: str,
    target_function: str,
    backend: str,
    total_duration_s: float,
    error: str | None,
    best_trial_id: str,
    best_error_mean: float,
    best_speedup_mean: float,
) -> dict:
    return {
        "run_id": run_id,
        "shader_id": shader_id,
        "target_function": target_function,
        "backend": backend,
        "total_duration_s": total_duration_s,
        "error": error,
        "sweep": {
            "best_trial_id": best_trial_id,
            "trials": [
                {
                    "trial_id": best_trial_id,
                    "status": "succeeded" if error is None else "failed",
                    "mse_mean": best_error_mean,
                    "speedup_ratio_mean": best_speedup_mean,
                }
            ],
        },
    }


def test_load_output_index_discovers_runs_and_suite_membership(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"

    newest_run_id = "Xds3zN_sdSphere_2026-05-13_125242"
    suite_run_id = "Xds3zN_sdBox_2026-05-12_101000"
    oldest_run_id = "Xds3zN_sdCone_20260420_145834"

    _write_json(
        output_dir / "runs" / newest_run_id / "summary.json",
        _make_run_summary(
            run_id=newest_run_id,
            shader_id="Xds3zN",
            target_function="sdSphere",
            backend="lut",
            total_duration_s=16.8,
            error=None,
            best_trial_id="trial-new",
            best_error_mean=9.57e-05,
            best_speedup_mean=0.96,
        ),
    )
    _write_json(
        output_dir / "runs" / suite_run_id / "summary.json",
        _make_run_summary(
            run_id=suite_run_id,
            shader_id="Xds3zN",
            target_function="sdBox",
            backend="mlp",
            total_duration_s=22.5,
            error="boom",
            best_trial_id="trial-suite",
            best_error_mean=3.14e-04,
            best_speedup_mean=1.05,
        ),
    )
    _write_json(
        output_dir / "runs" / oldest_run_id / "summary.json",
        _make_run_summary(
            run_id=oldest_run_id,
            shader_id="Xds3zN",
            target_function="sdCone",
            backend="lut",
            total_duration_s=9.2,
            error=None,
            best_trial_id="trial-old",
            best_error_mean=1.11e-04,
            best_speedup_mean=0.88,
        ),
    )

    _write_json(
        output_dir / "suites" / "suite_2026-05-12_232606" / "suite_summary.json",
        {
            "suite_id": "suite_2026-05-12_232606",
            "started_at": "2026-05-12T23:26:06",
            "duration_s": 2.96,
            "input_configs": ["sdBox.json"],
            "total_planned_runs": 1,
            "total_executed": 1,
            "total_succeeded": 0,
            "total_failed": 1,
            "runs": [{"run_id": suite_run_id}],
        },
    )

    index = load_output_index(output_dir)

    assert [run.run_id for run in index.runs] == [
        newest_run_id,
        suite_run_id,
        oldest_run_id,
    ]
    assert [run.run_id for run in index.standalone_runs] == [
        newest_run_id,
        oldest_run_id,
    ]

    newest = index.run_by_id[newest_run_id]
    assert newest.started_at_label == "2026-05-13 12:52:42"
    assert newest.suite_id is None
    # The on-disk fixture writes legacy `mse_mean`; the loader normalises to
    # the new `error_mean` field, exercising the read-side compatibility shim.
    assert newest.error_mean == 9.57e-05
    assert newest.speedup_ratio_mean == 0.96

    suite_run = index.run_by_id[suite_run_id]
    assert suite_run.suite_id == "suite_2026-05-12_232606"
    assert suite_run.status == "failure"
    assert suite_run.total_duration_s == 22.5

    assert len(index.suites) == 1
    assert index.suites[0].suite_id == "suite_2026-05-12_232606"
    assert index.suites[0].run_ids == [suite_run_id]


def test_signature_details_extracts_dims_and_param_names(tmp_path: Path) -> None:
    run_dir = tmp_path / "output" / "runs" / "Xds3zN_sdSphere_2026-05-13_125242"
    shader_dir = run_dir / "shaders"
    shader_dir.mkdir(parents=True, exist_ok=True)
    (shader_dir / "Xds3zN_infer.slang").write_text(
        """
float sdSphere(float3 p, float s) {
    return length(p) - s;
}
""".strip(),
        encoding="utf-8",
    )

    run = SimpleNamespace(run_dir=run_dir, target_function="sdSphere")
    signature = _signature_details(run)

    assert signature["signature"] == "sdSphere(p: float3, s: float) -> float"
    assert signature["input_dims"] == 4
    assert signature["output_dims"] == 1
    assert signature["param_names"] == ["p", "s"]


def test_load_run_reads_dataset_collection_stats(tmp_path: Path) -> None:
    run_dir = tmp_path / "output" / "runs" / "Xds3zN_sdSphere_2026-05-13_125242"
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        run_dir / "summary.json",
        {
            "run_id": run_dir.name,
            "shader_id": "Xds3zN",
            "target_function": "sdSphere",
            "backend": "mlp",
        },
    )
    _write_json(
        run_dir / "config.json",
        {
            "dataset": {
                "train_samples": 6000000,
                "validation_samples": 20000,
                "time_interval": [0.0, 1.0],
                "max_collection_renders": 10,
            }
        },
    )
    _write_json(
        run_dir / "dataset" / "stats.json",
        {
            "fan_in": 4,
            "fan_out": 1,
            "collection_duration_s": 4.25,
            "train": {
                "min": [-1.0, -0.5, -2.0, 0.25, -0.1],
                "max": [1.0, 0.5, 2.0, 0.25, 1.1],
            },
            "validation": {
                "min": [-0.9, -0.4, -1.9, 0.25, -0.2],
                "max": [0.9, 0.4, 1.9, 0.25, 1.0],
            },
            "extra": {"frames_rendered": 10},
        },
    )

    run = load_run(run_dir)

    assert run.dataset_stats is not None
    assert run.dataset_stats.collection_duration_s == 4.25
    assert run.dataset_stats.frames_rendered == 10
    assert run.dataset_stats.fan_in == 4
    assert run.dataset_stats.fan_out == 1
    assert run.dataset_stats.train_min == [-1.0, -0.5, -2.0, 0.25, -0.1]
    assert run.dataset_stats.validation_max == [0.9, 0.4, 1.9, 0.25, 1.0]
