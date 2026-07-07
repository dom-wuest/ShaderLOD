"""Output directory layout for one pipeline run."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
    return safe or "batch"


@dataclass
class RunPaths:
    """All output paths derived from one pipeline invocation.

    Layout:

        output/runs/<shader-id>_<target>_<YYYY-MM-DD_HHMMSS>_<hex4>/
            run.log
            config.json                  (verbatim user input)
            resolved_config.json         (after defaults)
            shaders/
            dataset/
            sweep/trials/                (created on demand)
            summary.json
    """

    root: Path
    shaders: Path = field(init=False)
    dataset: Path = field(init=False)
    sweep: Path = field(init=False)
    trials: Path = field(init=False)

    def __post_init__(self) -> None:
        self.shaders = self.root / "shaders"
        self.dataset = self.root / "dataset"
        self.sweep = self.root / "sweep"
        self.trials = self.sweep / "trials"

    @property
    def run_id(self) -> str:
        return self.root.name

    @property
    def log_file(self) -> Path:
        return self.root / "run.log"

    @property
    def config_copy(self) -> Path:
        return self.root / "config.json"

    @property
    def resolved_config(self) -> Path:
        return self.root / "resolved_config.json"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @property
    def reference_eval_report(self) -> Path:
        return self.root / "reference_eval_report.json"

    @property
    def reference_eval_report_post(self) -> Path:
        return self.root / "reference_eval_report_post.json"

    @property
    def sweep_id_file(self) -> Path:
        return self.sweep / "sweep_id.txt"

    @property
    def pareto_file(self) -> Path:
        return self.sweep / "pareto_frontier.json"

    @property
    def best_file(self) -> Path:
        return self.sweep / "best.json"

    def trial_dir(self, trial_id: str) -> Path:
        # Trial IDs from Ax already include the "trial_" prefix
        # (e.g. "trial_0001"); avoid double-prefixing.
        name = trial_id if trial_id.startswith("trial_") else f"trial_{trial_id}"
        return self.trials / name

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=False)
        self.shaders.mkdir()
        self.dataset.mkdir()


def build_run_paths(
    output_root: Path | str, shader_id: str, target_function: str
) -> RunPaths:
    """Return a fresh :class:`RunPaths` with a unique ``runs/<id>_<target>_<ts>_<hex4>`` directory."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = secrets.token_hex(2)
    run_id = f"{shader_id}_{target_function}_{ts}_{suffix}"
    return RunPaths(root=Path(output_root) / "runs" / run_id)


@dataclass
class SuitePaths:
    """Output paths for a multi-run suite (created when > 1 run is dispatched).

    Layout:

        output/suites/suite_<name>_<YYYY-MM-DD_HHMMSS>/
            suite.log              (plain-text run log)
            suite_summary.json     (structured outcomes + run_ids)
            configs/               (copies of all input configs)
    """

    root: Path

    @property
    def suite_id(self) -> str:
        return self.root.name

    @property
    def name(self) -> str:
        """Extract the human-readable name from the suite folder name."""
        match = re.match(r"suite_(.+)_\d{4}-\d{2}-\d{2}_\d{6}$", self.root.name)
        return match.group(1) if match else self.root.name

    @property
    def log_file(self) -> Path:
        return self.root / "suite.log"

    @property
    def summary(self) -> Path:
        return self.root / "suite_summary.json"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def resolved_configs_dir(self) -> Path:
        return self.root / "resolved_configs"

    @property
    def status_file(self) -> Path:
        return self.root / "suite_status.json"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.configs_dir.mkdir(exist_ok=True)
        self.resolved_configs_dir.mkdir(exist_ok=True)


def build_suite_paths(output_root: Path | str, name: str = "batch") -> SuitePaths:
    """Return a fresh :class:`SuitePaths` for a ``suites/suite_<name>_<ts>`` directory."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    safe_name = _sanitize_name(name)
    return SuitePaths(root=Path(output_root) / "suites" / f"suite_{safe_name}_{ts}")
