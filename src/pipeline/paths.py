"""Output directory layout for one pipeline run."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class RunPaths:
    """All output paths derived from one pipeline invocation.

    Layout:

        output/<shader-id>_<YYYY-MM-DD_HHMMSS>/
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
    def sweep_id_file(self) -> Path:
        return self.sweep / "sweep_id.txt"

    def trial_dir(self, wandb_run_id: str) -> Path:
        return self.trials / f"trial_{wandb_run_id}"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=False)
        self.shaders.mkdir()
        self.dataset.mkdir()


def build_run_paths(
    output_root: Path | str, shader_id: str, target_function: str
) -> RunPaths:
    """Return a fresh :class:`RunPaths` for a unique ``<id>_<target_function>_<ts>`` directory."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return RunPaths(root=Path(output_root) / f"{shader_id}_{target_function}_{ts}")


@dataclass
class SuitePaths:
    """Output paths for a multi-run suite (created when > 1 run is dispatched).

    Layout:

        output/suite_<YYYY-MM-DD_HHMMSS>/
            suite.log              (plain-text run log)
            suite_summary.json     (structured outcomes + function analyses)
            configs/               (copies of all input configs)
    """

    root: Path

    @property
    def suite_id(self) -> str:
        return self.root.name

    @property
    def log_file(self) -> Path:
        return self.root / "suite.log"

    @property
    def summary(self) -> Path:
        return self.root / "suite_summary.json"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.configs_dir.mkdir(exist_ok=True)


def build_suite_paths(output_root: Path | str) -> SuitePaths:
    """Return a fresh :class:`SuitePaths` for a unique ``suite_<ts>`` directory."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return SuitePaths(root=Path(output_root) / f"suite_{ts}")
