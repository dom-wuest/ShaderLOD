"""Pipeline-level exceptions.

`PipelineError` aborts the run; `TrialFailure` is caught at the trial
boundary so a single bad sweep sample does not kill the rest.
"""

from __future__ import annotations


class PipelineError(RuntimeError):
    """Fatal error: validation or orchestration cannot continue."""


class TrialFailure(RuntimeError):
    """Recoverable error inside a single sweep trial.

    Raised (or wrapped around the original exception) inside a trial body so
    the surrogate stage can mark the trial as failed and proceed.
    """

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.__cause__ = cause
