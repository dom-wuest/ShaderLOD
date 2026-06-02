"""CPU-side wall-clock profiler for the training hot path.

Companion to :class:`common.GpuProfiler.GpuProfiler`. Where the GPU profiler
times command-buffer regions via timestamp queries, this one times *CPU* work
(numpy permutation, command recording, readback/sync, early stopping, W&B
logging) with :func:`time.perf_counter`.

Design goals — identical ergonomics to the GPU profiler:

* Always present on the hot path. Call sites hold a real :class:`CpuProfiler`
  (never ``None``), so there are no ``if profiler is not None`` checks scattered
  through the training loop.
* Zero overhead when disabled. With the profiler below a region's level the
  ``region(...)`` context manager is a bare ``yield`` — no timing, no
  allocation, no bookkeeping.
* Configurable granularity via :class:`ProfileLevel` (``OFF`` / ``COARSE`` /
  ``FINE``). Each ``region`` declares the minimum level at which it records.

Regions nest exactly like the GPU profiler: ``collect()`` drains the regions
recorded since the last call and returns a tree of :class:`RegionTiming`
(durations in milliseconds), while :meth:`totals_s` exposes cumulative
per-region wall-clock totals across the profiler's whole lifetime (used for the
trial-level summary written to W&B).

Usage sketch::

    cpu = CpuProfiler(level=ProfileLevel.FINE)
    for epoch in range(n):
        with cpu.region("permutation", level=ProfileLevel.FINE):
            provider.begin_epoch(...)
        tree = cpu.collect()          # per-epoch RegionTiming list, resets roots
    print(cpu.totals_s())             # {'permutation': 0.42, ...} cumulative seconds
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterator, Optional

# Reuse the generic duration-tree types from the GPU profiler — they are not
# GPU-specific (a name + optional duration + children), and `train_model`
# already aggregates GPU and CPU trees through the same helper.
from .GpuProfiler import RegionTiming, aggregate_region_means  # noqa: F401

__all__ = ["ProfileLevel", "CpuProfiler", "RegionTiming", "aggregate_region_means"]


class ProfileLevel(IntEnum):
    """How much CPU profiling to record. Higher includes everything lower."""

    OFF = 0
    COARSE = 1
    FINE = 2

    @classmethod
    def parse(cls, value: "str | ProfileLevel") -> "ProfileLevel":
        """Coerce a name (``"off"``/``"coarse"``/``"fine"``) or member to a level."""
        if isinstance(value, ProfileLevel):
            return value
        if isinstance(value, str):
            try:
                return cls[value.strip().upper()]
            except KeyError:
                pass
        raise ValueError(
            f"invalid CPU profile level {value!r}; expected one of "
            f"{[m.name.lower() for m in cls]}"
        )


@dataclass
class _PendingCpuRegion:
    """Internal: a region currently open or closed-but-undrained."""

    name: str
    start: float
    end: Optional[float] = None
    children: list["_PendingCpuRegion"] = field(default_factory=list)


class CpuProfiler:
    """Wall-clock profiler with a configurable recording level.

    A single instance is reused across many epochs; call :meth:`collect` at a
    natural boundary (e.g. end of epoch) to drain the regions recorded since the
    previous call.
    """

    def __init__(self, level: "str | ProfileLevel" = ProfileLevel.OFF) -> None:
        self.level = ProfileLevel.parse(level)
        self._open_stack: list[_PendingCpuRegion] = []
        self._closed_roots: list[_PendingCpuRegion] = []
        self._totals_s: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Region API
    # ------------------------------------------------------------------

    @contextmanager
    def region(
        self, name: str, *, level: ProfileLevel = ProfileLevel.COARSE
    ) -> Iterator[None]:
        """Time ``name`` when the profiler is at or above ``level``.

        The disabled / below-threshold path is intentionally a bare ``yield``:
        no timing, no allocation, no bookkeeping. This is the always-on cost the
        hot path pays, so it must stay negligible.
        """
        if self.level < level:
            yield
            return

        start = time.perf_counter()
        pending = _PendingCpuRegion(name=name, start=start)
        self._open_stack.append(pending)
        try:
            yield
        finally:
            popped = self._open_stack.pop()
            assert popped is pending, "CpuProfiler region stack corrupted"
            pending.end = time.perf_counter()

            if self._open_stack:
                self._open_stack[-1].children.append(pending)
            else:
                self._closed_roots.append(pending)

            self._totals_s[name] = self._totals_s.get(name, 0.0) + (pending.end - start)

    # ------------------------------------------------------------------
    # Readback
    # ------------------------------------------------------------------

    def collect(self) -> list[RegionTiming]:
        """Drain the regions recorded since the last call into a timing tree.

        Returns an empty list when nothing was recorded (disabled, or no
        in-level regions since the last drain). Resets the per-drain root list
        but keeps the cumulative :meth:`totals_s`.
        """
        if self._open_stack:
            raise RuntimeError(
                "CpuProfiler.collect() called with open regions: "
                f"{[r.name for r in self._open_stack]}"
            )
        pending_roots = self._closed_roots
        self._closed_roots = []
        return [self._materialize(p) for p in pending_roots]

    def totals_s(self) -> dict[str, float]:
        """Cumulative wall-clock seconds per region name over the profiler's life."""
        return dict(self._totals_s)

    def reset(self) -> None:
        """Discard pending regions and cumulative totals."""
        self._open_stack.clear()
        self._closed_roots.clear()
        self._totals_s.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _materialize(self, pending: _PendingCpuRegion) -> RegionTiming:
        duration_ms: Optional[float] = None
        if pending.end is not None:
            duration_ms = max(0.0, (pending.end - pending.start) * 1000.0)
        return RegionTiming(
            name=pending.name,
            duration_ms=duration_ms,
            children=[self._materialize(c) for c in pending.children],
        )
