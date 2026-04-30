"""Runtime helpers: device construction and per-run file logging."""

from __future__ import annotations

import logging
from pathlib import Path

import slangpy as spy

from common import create_spy_device
from common.Logger import (
    ColoredFormatter,
    LogLevel,
    add_file_logging,
    get_logger,
    init_logger,
)


_LOG_LEVELS: dict[str, LogLevel] = {
    "silent": LogLevel.SILENT,
    "error": LogLevel.ERROR,
    "warn": LogLevel.WARN,
    "info": LogLevel.INFO,
    "debug": LogLevel.DEBUG,
    "verbose": LogLevel.VERBOSE,
    "trace": LogLevel.TRACE,
}


def parse_log_level(name: str) -> LogLevel:
    return _LOG_LEVELS.get(name.lower().strip(), LogLevel.INFO)


def setup_logging(log_level: LogLevel, log_file: Path) -> None:
    """Initialise the global logger and attach a per-run file handler."""
    init_logger(level=log_level)
    handler = add_file_logging(str(log_file))
    # The shared formatter strips ANSI; ensure it's installed even though
    # `add_file_logging` already does so. Defensive in case of refactors.
    handler.setFormatter(ColoredFormatter(use_colors=False))
    handler.setLevel(logging.DEBUG)


def build_device(include_paths: list[Path]) -> spy.Device:
    """Build a slangpy device with the given shader include paths."""
    return create_spy_device(
        include_paths=list(include_paths),
        enable_debug_layers=False,
        enable_compilation_reports=False,
    )


log = get_logger  # re-export for downstream stages
