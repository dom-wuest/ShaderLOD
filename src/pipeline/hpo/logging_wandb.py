"""Per-trial W&B logger.

W&B is always the run logger, even when Ax drives optimization. This
module wraps :func:`wandb.init` / ``run.finish`` in a context manager
so the runner can attach a fresh W&B run to every trial regardless of
which backend produced the suggestion.

When the W&B backend is the optimizer, the W&B agent calls
:func:`wandb.init` for us — we just inherit the already-active run via
``wandb.run``. The :class:`WandbTrialLogger` is constructed with the
appropriate mode and yields the active run.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import wandb

from .base import TrialContext, TrialSuggestion


@contextmanager
def wandb_trial_logger(
    *,
    suggestion: TrialSuggestion,
    ctx: TrialContext,
    sweep_owned: bool,
    group: str | None,
    extra_tags: list[str] | None = None,
) -> Iterator[wandb.Run]:
    """Yield a wandb run for one trial.

    ``sweep_owned=True`` (W&B optimizer): the agent callback already
    called :func:`wandb.init` and handed us the live :class:`wandb.Run`
    via ``suggestion.handle``. We pass it through; the callback owns
    finishing it.

    ``sweep_owned=False`` (Ax or fixed-trial): we open and close a fresh
    wandb run here.
    """
    if sweep_owned:
        run = suggestion.handle
        assert isinstance(run, wandb.Run), (
            "wandb_trial_logger(sweep_owned=True) requires a wandb.Run handle "
            "on the suggestion."
        )
        yield run
        return

    wandb_cfg = ctx.pipeline_cfg.logging.wandb
    tags = list(wandb_cfg.tags) + (extra_tags or [])
    run = wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        mode=wandb_cfg.mode,
        dir=str(ctx.paths.root),
        name=suggestion.trial_id,
        tags=tags,
        group=group,
        reinit=True,
    )
    # Surface the optimizer-suggested params in the W&B UI config view.
    if suggestion.params:
        try:
            run.config.update(suggestion.params, allow_val_change=True)
        except Exception:  # noqa: BLE001 — never let logging kill the trial
            pass
    try:
        yield run
    finally:
        run.finish()
