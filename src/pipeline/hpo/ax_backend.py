"""Ax (Meta Adaptive Experimentation) optimizer backend.

Translates :class:`HpoSpec` into Ax client configuration, then drives
``client.get_next_trials`` / ``client.complete_trial`` in the runner
loop. W&B is still the *logger* for these trials — see
:func:`pipeline.hpo.logging_wandb.wandb_trial_logger`.

Supports single-objective + outcome/parameter constraints, multi-objective
with the hard-wired ``minimize error / maximize speedup`` axes, and
Sobol-only "random" strategy via ``configure_generation_strategy``.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..errors import PipelineError
from .base import HpoSpec, OptimizerBackend, TrialContext, TrialOutcome, TrialSuggestion

# Metric name reported to Ax in single-objective mode. Ax minimises by
# default; ``"-objective_score"`` would minimise our maximised score, so
# we instead report the *negated* score under the same key and tell Ax
# to minimise — but the cleaner pattern is to maximise the unprefixed key.
_SINGLE_OBJECTIVE_METRIC = "objective_score"


class AxBackend:
    """OptimizerBackend implementation backed by ``ax.api.client.Client``."""

    name = "ax"
    sweep_owned = False  # the runner must call wandb.init per trial

    def __init__(self) -> None:
        self._spec: HpoSpec | None = None
        self._ctx: TrialContext | None = None
        self._client: Any = None
        self._pending: dict[str, tuple[int, dict[str, Any]]] = {}
        self._completed: list[TrialOutcome] = []
        self._trial_index: int = 0
        self._budget: int = 0
        self._sweep_token: str = ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, spec: HpoSpec, ctx: TrialContext) -> None:
        # Imports kept local so ax-platform is only required when ax is selected.
        from ax.api.client import Client

        self._spec = spec
        self._ctx = ctx
        self._budget = spec.trials
        self._sweep_token = f"ax-{ctx.paths.run_id}"
        self._known_metrics: set[str] = set()

        if spec.strategy == "grid":
            raise PipelineError(
                "strategy='grid' requires optimizer='wandb'. Ax does not support "
                "grid search natively."
            )

        client = Client()

        ax_parameters = [p.to_ax_config() for p in spec.parameters]
        ax_parameter_constraints = spec.constraints.parameter_ax_strings() or None
        client.configure_experiment(
            parameters=ax_parameters,
            parameter_constraints=ax_parameter_constraints,
        )

        objective_str = self._objective_string(spec)
        outcome_constraints = spec.constraints.outcome_ax_strings() or None
        client.configure_optimization(
            objective=objective_str,
            outcome_constraints=outcome_constraints,
        )

        # Track which metrics Ax will accept in complete_trial.raw_data.
        # Anything passed beyond objective + outcome-constraint metrics
        # makes Ax raise UserInputError (signature lookup failure).
        if spec.objective_mode == "multi":
            self._known_metrics.update({"error", "speedup"})
        else:
            self._known_metrics.add(_SINGLE_OBJECTIVE_METRIC)
        for c in spec.constraints.outcome:
            self._known_metrics.add(c.metric)

        if spec.strategy == "random":
            # Sobol-only generation strategy: skip the Bayesian phase entirely.
            try:
                client.configure_generation_strategy(
                    initialization_budget=spec.trials,
                    use_existing_trials_for_initialization=True,
                )
            except TypeError:
                # Older Ax signatures used a different kwarg name; fall back to
                # leaving the default strategy (still mostly Sobol for small N).
                client.configure_generation_strategy()

        # Persist a discoverable token so the dashboard/loader can group runs
        # alongside the W&B-sweep case (where sweep_id_file holds the W&B id).
        ctx.paths.sweep_id_file.write_text(self._sweep_token, encoding="utf-8")
        self._client = client

    @staticmethod
    def _objective_string(spec: HpoSpec) -> str:
        if spec.objective_mode == "multi":
            # Minimise error, maximise speedup. Ax uses "-name" for minimise.
            return "-error, speedup"
        # Single-objective: our scalar is maximised. Ax accepts a bare name
        # for maximisation in newer releases.
        return _SINGLE_OBJECTIVE_METRIC

    # ------------------------------------------------------------------
    # Poll / report
    # ------------------------------------------------------------------

    def next_trial(self) -> Optional[TrialSuggestion]:
        if self._trial_index >= self._budget:
            return None
        assert self._client is not None
        try:
            trials = self._client.get_next_trials(max_trials=1)
        except Exception as exc:  # noqa: BLE001 — bubble up with context
            raise PipelineError(f"Ax client failed to suggest a trial: {exc}") from exc
        if not trials:
            return None
        # Ax returns {trial_index: params}; only one entry because max_trials=1.
        ax_index, params = next(iter(trials.items()))
        self._trial_index += 1
        trial_id = f"trial_{self._trial_index:04d}"
        self._pending[trial_id] = (int(ax_index), dict(params))
        return TrialSuggestion(
            trial_id=trial_id, params=dict(params), handle=int(ax_index)
        )

    def report(self, outcome: TrialOutcome) -> None:
        assert self._client is not None
        ax_index, _ = self._pending.pop(outcome.trial_id, (None, None))  # type: ignore[assignment]
        if ax_index is None:
            # Defensive: a backend that reported an unknown trial — log and skip.
            return
        outcome.extra.setdefault("ax_index", int(ax_index))
        if outcome.status == "succeeded":
            raw_data = self._raw_data_for_ax(outcome)
            self._client.complete_trial(trial_index=ax_index, raw_data=raw_data)
        else:
            try:
                self._client.mark_trial_failed(trial_index=ax_index)
            except Exception:  # noqa: BLE001 — older Ax variants may differ
                # Fall back: complete with sentinel large losses so Ax avoids
                # the region without crashing the run.
                self._client.complete_trial(
                    trial_index=ax_index, raw_data=self._failure_sentinel()
                )
        self._completed.append(outcome)

    def _raw_data_for_ax(self, outcome: TrialOutcome) -> dict[str, float]:
        """Project the outcome onto the subset of metrics Ax registered.

        Ax raises ``UserInputError`` if ``complete_trial`` receives a metric
        not declared as an objective or outcome constraint, so we filter
        strictly against :attr:`_known_metrics`.
        """
        assert self._spec is not None
        full: dict[str, float] = {
            "error": float(outcome.metrics.get("error", 1.0)),
            "speedup": float(outcome.metrics.get("speedup", 0.0)),
            _SINGLE_OBJECTIVE_METRIC: float(
                outcome.metrics.get("objective_score", float("-inf"))
            ),
        }
        return {k: v for k, v in full.items() if k in self._known_metrics}

    def _failure_sentinel(self) -> dict[str, float]:
        # Bad-but-finite values so the GP doesn't see NaN. ``error=1`` is the
        # worst possible texture metric; ``speedup=0`` is "infinitely slow".
        full = {"error": 1.0, "speedup": 0.0, _SINGLE_OBJECTIVE_METRIC: float("-inf")}
        return {k: v for k, v in full.items() if k in self._known_metrics}

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def best(self) -> Optional[TrialOutcome]:
        assert self._spec is not None
        succeeded = [o for o in self._completed if o.status == "succeeded"]
        if not succeeded:
            return None
        if self._spec.objective_mode == "multi":
            # Representative point: maximum speedup amongst feasible trials.
            return max(succeeded, key=lambda o: o.metrics.get("speedup", float("-inf")))
        return max(
            succeeded, key=lambda o: o.metrics.get("objective_score", float("-inf"))
        )

    def pareto(self) -> list[TrialOutcome]:
        assert self._spec is not None and self._client is not None
        if self._spec.objective_mode != "multi":
            return []
        try:
            frontier = self._client.get_pareto_frontier(use_model_predictions=False)
        except Exception:  # noqa: BLE001
            return []
        # Frontier entries are (params, metrics, idx, arm_name); we already have
        # outcomes recorded by trial_id, so match on Ax index.
        ax_index_to_outcome: dict[int, TrialOutcome] = {}
        for outcome in self._completed:
            handle = outcome.extra.get("ax_index")
            if handle is not None:
                ax_index_to_outcome[int(handle)] = outcome
        result: list[TrialOutcome] = []
        for _, _, ax_idx, _ in frontier:
            mapped = ax_index_to_outcome.get(int(ax_idx))
            if mapped is not None:
                result.append(mapped)
        return result

    def finalize(self) -> None:
        if self._client is None or self._spec is None or self._ctx is None:
            return
        sweep_dir = self._ctx.paths.sweep
        sweep_dir.mkdir(exist_ok=True)

        # Best (always, single + multi).
        best_outcome = self.best()
        if best_outcome is not None:
            (sweep_dir / "best.json").write_text(
                json.dumps(
                    {
                        "trial_id": best_outcome.trial_id,
                        "metrics": best_outcome.metrics,
                        "extra": best_outcome.extra,
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

        # Pareto frontier (multi-obj only).
        if self._spec.objective_mode != "multi":
            return
        try:
            frontier = self._client.get_pareto_frontier(use_model_predictions=False)
        except Exception:  # noqa: BLE001 — finalize must not crash the run
            return
        entries: list[dict[str, Any]] = []
        for params, metrics, ax_idx, _ in frontier:
            entries.append(
                {
                    "ax_index": int(ax_idx),
                    "params": dict(params),
                    "metrics": {
                        k: float(v[0]) if isinstance(v, tuple) else float(v)
                        for k, v in metrics.items()
                    },
                }
            )
        (sweep_dir / "pareto_frontier.json").write_text(
            json.dumps({"entries": entries}, indent=2), encoding="utf-8"
        )
