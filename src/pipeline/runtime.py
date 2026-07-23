"""Runtime helpers: device construction and per-run file logging."""

from __future__ import annotations

import logging
from pathlib import Path

import slangpy as spy

from common import create_spy_device
from common.Logger import (
    ColoredFormatter,
    LogCategory,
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


def build_device(
    include_paths: list[Path], enable_compilation_reports: bool = False
) -> spy.Device:
    """Build a slangpy device with the given shader include paths.

    ``enable_compilation_reports`` makes slang-rhi log per-entry-point compile
    times and target-code sizes; :class:`common.SpirvCapture.CompilationReportCapture`
    turns those log lines back into data.
    """
    return create_spy_device(
        include_paths=list(include_paths),
        enable_debug_layers=False,
        enable_compilation_reports=enable_compilation_reports,
    )


def close_device(device: spy.Device | None) -> None:
    """Release a device so its Vulkan slot can be reclaimed. Never raises.

    Vulkan caps concurrent logical devices (~39 here) and neither closing nor
    dropping alone releases one: ``close()`` breaks the internal cycles that
    otherwise keep the device alive forever, and the slot comes back only once
    the last Python reference to it dies. Both must happen, so every device
    needs an explicit close or a long-running suite exhausts the driver.
    """
    if device is None:
        return
    try:
        device.close()
    except Exception as exc:  # noqa: BLE001 — must not mask an in-flight error
        get_logger().warn(f"Device close failed: {exc}", category=LogCategory.SYSTEM)


def live_device_count() -> int:
    """Number of slangpy devices still alive in this process."""
    return len(spy.Device.get_created_devices())


log = get_logger  # re-export for downstream stages
