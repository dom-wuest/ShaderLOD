"""Standalone GPU metric sampler — a *separate process* for even-spaced NVML polling.

This is launched by ``frame_time_trace.py --gpu-monitor`` as its own OS process (never a
thread) and samples the GPU via pynvml at a fixed interval, writing one CSV row per tick.

Why a process and not a thread: a previous thread-based sampler drifted badly (2-4 ms of
jitter between samples) because the GIL + scheduler stall the sampling thread whenever the
render thread is busy. A dedicated process with a drift-corrected sleep loop keeps the
samples evenly spaced regardless of what the render process is doing.

Sync model: every row is stamped with ``time.time()`` (wall epoch seconds). The parent
records the same epoch clock around its render windows (``monitor_windows.csv``), so the
two are aligned without any IPC. The monitor itself is phase-agnostic — it just samples
continuously through cooldown and render.

Shutdown: the parent creates ``--stop-file`` when it is done; the monitor notices it on the
next tick and exits cleanly (flushing the CSV). Rows are flushed every tick so even a hard
kill loses at most the current sample.

Usage (standalone, for validation):
    uv run experiments/FrameTimeTrace/gpu_monitor.py --out g.csv --interval-ms 5
    # Ctrl-C to stop, or create the --stop-file path.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

with warnings.catch_warnings():
    # nvidia-ml-py ships a `pynvml` shim that emits a FutureWarning on import; the API is
    # identical and we import it deliberately, so silence the one-time notice.
    warnings.simplefilter("ignore", FutureWarning)
    import pynvml

# Throttle / clock-event reason bits, most-informative first. The current API is
# ``nvmlClocksEventReason*``; older pynvml exposes the identical values under
# ``nvmlClocksThrottleReason*``. We resolve whichever exists so the decode never crashes.
_THROTTLE_BITS = [
    "GpuIdle",
    "ApplicationsClocksSetting",
    "SwPowerCap",
    "HwSlowdown",
    "SyncBoost",
    "SwThermalSlowdown",
    "HwThermalSlowdown",
    "HwPowerBrakeSlowdown",
    "DisplayClockSetting",
]


def _resolve(*names: str):
    """Return the first attribute present on pynvml, else None (API-version tolerant)."""
    for name in names:
        fn = getattr(pynvml, name, None)
        if fn is not None:
            return fn
    return None


_get_event_reasons = _resolve(
    "nvmlDeviceGetCurrentClocksEventReasons",
    "nvmlDeviceGetCurrentClocksThrottleReasons",
)


def _build_reason_masks() -> list[tuple[int, str]]:
    masks: list[tuple[int, str]] = []
    for label in _THROTTLE_BITS:
        val = None
        for prefix in ("nvmlClocksEventReason", "nvmlClocksThrottleReason"):
            val = getattr(pynvml, prefix + label, None)
            if val is not None:
                break
        if val:
            masks.append((int(val), label))
    return masks


_REASON_MASKS = _build_reason_masks()


def _decode_reasons(bits: int) -> str:
    if not bits:
        return "None"
    hit = [label for mask, label in _REASON_MASKS if bits & mask]
    return "|".join(hit) if hit else f"0x{bits:x}"


_FIELDS = [
    "epoch",
    "sm_mhz",
    "mem_mhz",
    "gfx_mhz",
    "util_gpu",
    "util_mem",
    "temp_c",
    "power_w",
    "pstate",
    "throttle_bits",
    "throttle_reasons",
]


def _sample(handle) -> dict[str, object]:
    """Read the full cheap metric set. Any single failing call -> blank for that field."""
    row: dict[str, object] = {k: "" for k in _FIELDS}
    row["epoch"] = f"{time.time():.6f}"

    def _try(key, fn):
        try:
            row[key] = fn()
        except Exception:
            pass  # leave blank; one bad read must not kill the loop

    _try("sm_mhz", lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
    _try(
        "mem_mhz", lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
    )
    _try(
        "gfx_mhz",
        lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS),
    )

    def _util():
        u = pynvml.nvmlDeviceGetUtilizationRates(handle)
        row["util_gpu"] = u.gpu
        row["util_mem"] = u.memory

    try:
        _util()
    except Exception:
        pass

    _try(
        "temp_c",
        lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
    )
    _try("power_w", lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
    _try("pstate", lambda: pynvml.nvmlDeviceGetPerformanceState(handle))

    if _get_event_reasons is not None:
        try:
            bits = int(_get_event_reasons(handle))
            row["throttle_bits"] = bits
            row["throttle_reasons"] = _decode_reasons(bits)
        except Exception:
            pass
    return row


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="CSV output path.")
    p.add_argument(
        "--interval-ms", type=float, default=5.0, help="Sample interval (default 5 ms)."
    )
    p.add_argument("--device-index", type=int, default=0, help="NVML device index.")
    p.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Exit cleanly once this file appears (parent's shutdown signal).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(int(args.device_index))
    except Exception as exc:  # best-effort: the experiment continues without us
        print(f"gpu_monitor: NVML init failed: {exc}", file=sys.stderr, flush=True)
        return 2

    interval = max(0.0, float(args.interval_ms) / 1000.0)
    stop_file = args.stop_file
    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"gpu_monitor: sampling device {args.device_index} every "
        f"{args.interval_ms:g} ms -> {args.out}",
        flush=True,
    )

    n = 0
    try:
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=_FIELDS)
            w.writeheader()
            fh.flush()
            start = time.perf_counter()
            i = 0
            while True:
                if stop_file is not None and stop_file.exists():
                    break
                w.writerow(_sample(handle))
                fh.flush()  # per-tick flush: a hard kill loses at most one sample
                n += 1
                i += 1
                # Drift-corrected schedule: aim at absolute tick times, not "sleep(interval)".
                target = start + i * interval
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    print(f"gpu_monitor: wrote {n} samples to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
