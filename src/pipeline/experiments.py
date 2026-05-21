"""Experiment grouping for suite folders.

A *suite folder* may contain two kinds of JSON files (recursively):

- **Experiment files** — filename ends with ``.experiment.json``. They define
  shared parameters for a group of runs and are never executed on their own.
  The experiment's lookup key is the filename stem (``foo.experiment.json``
  → ``foo``). Body fields are otherwise identical to a normal pipeline config
  but every field is optional except those the children leave unspecified.
  Two extra top-level fields are recognised:

      ``name``        — human-readable display name (defaults to the key).
      ``description`` — free-form text, surfaced in the suite status file.

- **Run files** — every other ``*.json``. A run may reference its experiment
  via the top-level ``"experiment": "<key>"`` field; the merger then layers
  the run's body on top of the experiment's body.  Runs without an
  ``experiment`` key are treated as standalone (no inheritance).

Merge rules (child wins):
    - dict values are deep-merged recursively;
    - lists, scalars, and ``null`` from the child replace the parent value
      wholesale (no list extension);
    - the child's ``experiment`` key is consumed by the resolver and recorded
      on the merged config so downstream code can group runs in plots/W&B.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import PipelineError

EXPERIMENT_SUFFIX = ".experiment.json"


@dataclass
class ExperimentDef:
    """A parsed experiment parent file."""

    key: str  # filename stem without the .experiment suffix
    name: str  # display name (falls back to key)
    description: str | None
    body: dict[str, Any]  # raw JSON minus name/description
    path: Path


@dataclass
class ResolvedRun:
    """One run after experiment inheritance has been applied."""

    source_path: Path  # original run config on disk
    merged: dict[str, Any]  # config dict ready for ``parse_config``
    experiment: ExperimentDef | None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _is_experiment_file(path: Path) -> bool:
    return path.name.endswith(EXPERIMENT_SUFFIX)


def _experiment_key(path: Path) -> str:
    return path.name[: -len(EXPERIMENT_SUFFIX)]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PipelineError(
            f"Config root must be an object, got {type(raw).__name__} (in {path})"
        )
    return raw


def _load_experiment(path: Path) -> ExperimentDef:
    raw = _read_json(path)
    key = _experiment_key(path)

    name_field = raw.pop("name", None)
    if name_field is not None and not isinstance(name_field, str):
        raise PipelineError(f"{path}: experiment 'name' must be a string")
    description = raw.pop("description", None)
    if description is not None and not isinstance(description, str):
        raise PipelineError(f"{path}: experiment 'description' must be a string")

    if "experiment" in raw:
        raise PipelineError(
            f"{path}: experiment files must not themselves contain an 'experiment' key"
        )

    return ExperimentDef(
        key=key,
        name=name_field or key,
        description=description,
        body=raw,
        path=path,
    )


def discover_suite(
    folder: Path,
) -> tuple[dict[str, ExperimentDef], list[Path]]:
    """Walk *folder* recursively, classifying every ``*.json`` file.

    Returns ``(experiments_by_key, run_paths)``.  Raises :class:`PipelineError`
    if two experiment files share the same key.
    """
    experiments: dict[str, ExperimentDef] = {}
    runs: list[Path] = []

    for path in sorted(folder.rglob("*.json")):
        if not path.is_file():
            continue
        if _is_experiment_file(path):
            exp = _load_experiment(path)
            if exp.key in experiments:
                prior = experiments[exp.key].path
                raise PipelineError(
                    f"Duplicate experiment key '{exp.key}': {prior} and {path}"
                )
            experiments[exp.key] = exp
        else:
            runs.append(path)

    return experiments, runs


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------


def deep_merge(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict combining *parent* and *child*.

    Dicts are merged recursively; every other value (lists, scalars, ``None``)
    from *child* replaces *parent* wholesale.  Neither input is mutated.
    """
    out: dict[str, Any] = {}
    for key, pval in parent.items():
        out[key] = _copy(pval)
    for key, cval in child.items():
        if key in out and isinstance(out[key], dict) and isinstance(cval, dict):
            out[key] = deep_merge(out[key], cval)
        else:
            out[key] = _copy(cval)
    return out


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def resolve_run(
    path: Path,
    experiments: dict[str, ExperimentDef],
) -> ResolvedRun:
    """Build the merged config dict for a single run file.

    Records the parent experiment's key on the merged dict (in the
    ``experiment`` field), so downstream consumers can group runs without
    re-reading the suite folder.
    """
    raw = _read_json(path)
    exp_ref = raw.get("experiment")
    if exp_ref is None:
        return ResolvedRun(source_path=path, merged=raw, experiment=None)

    if not isinstance(exp_ref, str):
        raise PipelineError(f"{path}: 'experiment' must be a string")

    if exp_ref not in experiments:
        known = sorted(experiments.keys()) or ["<none>"]
        raise PipelineError(
            f"{path}: references unknown experiment '{exp_ref}'. Available: {known}"
        )

    exp = experiments[exp_ref]
    merged = deep_merge(exp.body, raw)
    merged["experiment"] = exp.key  # canonical key, in case of casing diffs
    return ResolvedRun(source_path=path, merged=merged, experiment=exp)


def resolve_all(
    folder: Path,
) -> tuple[dict[str, ExperimentDef], list[ResolvedRun]]:
    """Discover *folder* and return all resolved runs in deterministic order."""
    experiments, run_paths = discover_suite(folder)
    return experiments, [resolve_run(p, experiments) for p in run_paths]
