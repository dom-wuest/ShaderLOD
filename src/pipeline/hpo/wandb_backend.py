"""W&B-sweep optimizer backend.

W&B drives both suggestion and logging here. The backend wraps
``wandb.sweep`` + ``wandb.agent`` into the poll/report shape expected by
:func:`run_hpo` by spawning a one-trial agent inside a thread and
exchanging suggestions/outcomes over two queues. This keeps the runner
optimizer-agnostic without forcing two different control flows.

The "fixed run" mode (no sweep parameters and no sweep_id) bypasses
W&B's sweep machinery entirely and yields N copies of the model defaults.
"""

from __future__ import annotations

import threading
from queue import Queue
from typing import Any, Optional

import wandb

from ..errors import PipelineError
from ..objectives import sweep_metric_for_objective
from .base import HpoSpec, OptimizerBackend, TrialContext, TrialOutcome, TrialSuggestion

_END_SENTINEL: Any = object()


class WandbBackend:
    """OptimizerBackend implementation backed by ``wandb.sweep``/``wandb.agent``."""

    name = "wandb"
    # Set by :func:`wandb_trial_logger` via the runner: every trial uses an
    # agent-owned run, not a fresh ``wandb.init`` call.
    sweep_owned = True

    def __init__(self) -> None:
        self._spec: HpoSpec | None = None
        self._ctx: TrialContext | None = None
        self._sweep_id: str | None = None
        self._group: str | None = None
        # Fixed-run state
        self._is_fixed: bool = False
        self._fixed_remaining: int = 0
        # Sweep-run state (agent thread + queues)
        self._agent_thread: threading.Thread | None = None
        self._suggestion_q: Queue[Any] | None = None
        self._outcome_q: Queue[TrialOutcome] | None = None
        self._trial_index: int = 0
        self._outcomes: list[TrialOutcome] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, spec: HpoSpec, ctx: TrialContext) -> None:
        if spec.objective_mode == "multi":
            raise PipelineError(
                "Multi-objective optimisation requires optimizer='ax'. "
                "W&B sweeps support only a single scalar objective."
            )
        if not spec.constraints.empty:
            raise PipelineError(
                "Outcome and parameter constraints require optimizer='ax'. "
                "W&B sweeps do not support constraints natively."
            )

        self._spec = spec
        self._ctx = ctx

        wandb_cfg = ctx.pipeline_cfg.logging.wandb
        existing_sweep_id = spec.wandb.get("sweep_id") or None
        has_params = bool(spec.parameters)

        # Fixed-run: no sweep parameters, no sweep_id → loop the defaults N times.
        if not has_params and not existing_sweep_id:
            self._is_fixed = True
            self._fixed_remaining = spec.trials
            self._group = ctx.paths.root.name
            self.sweep_owned = False  # we call wandb.init ourselves
            return

        if existing_sweep_id:
            self._sweep_id = existing_sweep_id
        else:
            assert spec.objective is not None
            wb_params = {p.name: p.to_wandb_dict() for p in spec.parameters}
            sweep_definition: dict[str, Any] = {
                "method": spec.strategy,
                "metric": sweep_metric_for_objective(spec.objective),
                "parameters": wb_params,
            }
            early_terminate = spec.wandb.get("early_terminate")
            if early_terminate:
                sweep_definition["early_terminate"] = dict(early_terminate)
            self._sweep_id = wandb.sweep(
                sweep_definition,
                project=wandb_cfg.project,
                entity=wandb_cfg.entity,
            )

        # Persist the sweep id for the dashboard / resume.
        ctx.paths.sweep_id_file.write_text(self._sweep_id, encoding="utf-8")

        # Spawn the agent in a worker thread. The agent calls _trial_callback
        # which blocks on the outcome queue; the main thread drives it via
        # next_trial / report.
        self._suggestion_q = Queue(maxsize=1)
        self._outcome_q = Queue(maxsize=1)
        self._agent_thread = threading.Thread(
            target=self._agent_main, name="wandb-agent", daemon=True
        )
        self._agent_thread.start()

    def _agent_main(self) -> None:
        assert self._spec is not None and self._ctx is not None
        wandb_cfg = self._ctx.pipeline_cfg.logging.wandb
        wandb.agent(
            self._sweep_id,
            function=self._trial_callback,
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            count=self._spec.trials,
        )
        # End-of-agent — signal next_trial() to stop polling.
        if self._suggestion_q is not None:
            self._suggestion_q.put(_END_SENTINEL)

    def _trial_callback(self) -> None:
        """Run inside the agent thread for each W&B-proposed trial.

        The agent has set the sweep env vars (WANDB_SWEEP_ID, run id, etc.)
        so ``wandb.init`` here joins the trial slot allocated by the agent.
        We pass the live ``Run`` object back to the runner as the suggestion
        handle; the runner's logger uses it directly without re-init.
        """
        assert self._suggestion_q is not None and self._outcome_q is not None
        assert self._ctx is not None
        wandb_cfg = self._ctx.pipeline_cfg.logging.wandb
        run = wandb.init(
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            mode=wandb_cfg.mode,
            dir=str(self._ctx.paths.root),
            tags=list(wandb_cfg.tags) + ["sweep-trial"],
            reinit=True,
        )
        try:
            params = dict(run.config) if run.config else {}
            suggestion = TrialSuggestion(trial_id=run.id, params=params, handle=run)
            self._suggestion_q.put(suggestion)
            # Block until the main thread reports the outcome. Then return so
            # the agent moves on to the next sweep config.
            self._outcome_q.get()
        finally:
            run.finish()

    # ------------------------------------------------------------------
    # Poll / report
    # ------------------------------------------------------------------

    def next_trial(self) -> Optional[TrialSuggestion]:
        assert self._spec is not None
        if self._is_fixed:
            if self._fixed_remaining <= 0:
                return None
            self._fixed_remaining -= 1
            self._trial_index += 1
            # The fixed-run trial id is synthesised. The wandb run id assigned
            # by wandb.init inside the logger will replace it after the fact,
            # but we need a stable id for output paths created BEFORE init.
            return TrialSuggestion(
                trial_id=f"fixed_{self._trial_index:04d}",
                params={},
                handle=None,
            )

        assert self._suggestion_q is not None
        item = self._suggestion_q.get()
        if item is _END_SENTINEL:
            return None
        return item

    def report(self, outcome: TrialOutcome) -> None:
        self._outcomes.append(outcome)
        if self._is_fixed:
            return
        assert self._outcome_q is not None
        self._outcome_q.put(outcome)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def best(self) -> Optional[TrialOutcome]:
        succeeded = [o for o in self._outcomes if o.status == "succeeded"]
        if not succeeded:
            return None
        return max(
            succeeded,
            key=lambda o: o.metrics.get("objective_score", float("-inf")),
        )

    def pareto(self) -> list[TrialOutcome]:
        return []

    def finalize(self) -> None:
        if self._agent_thread is not None:
            self._agent_thread.join(timeout=5.0)
