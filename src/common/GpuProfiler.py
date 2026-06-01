"""GPU profiling utility for slangpy command/pass encoders.

Wraps `push_debug_group` / `pop_debug_group` (always emitted, near-zero cost
and what Nsight Graphics keys off for named timeline regions) and
`write_timestamp` (opt-in, drives nanosecond GPU timings).

Regions nest: each ``region(...)`` context manager pushes a debug group and,
when timestamps are enabled, allocates a pair of slots in the shared
:class:`QueryPool`. ``collect()`` reads back the resolved timestamps and
returns a tree of :class:`RegionTiming` matching the nesting order. With
timestamps disabled, the same call sites still emit named regions for
external profilers (Nsight Graphics, RenderDoc) at zero readback cost.

Usage sketch::

    profiler = GpuProfiler(device, timestamps_enabled=True)
    cmd = device.create_command_encoder()
    with profiler.region(cmd, "train_step", color=COLOR_TRAIN):
        train_batch_fn.append_to(cmd, ...)
        optimizer_step_fn.append_to(cmd, ...)
    device.submit_command_buffer(cmd.finish())
    timings = profiler.collect()  # blocks on GPU, returns RegionTiming tree
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np
import slangpy as spy


# Default color palette by category — purely cosmetic, surfaces in Nsight.
COLOR_TRAIN: tuple[float, float, float] = (0.20, 0.60, 0.90)
COLOR_EVAL: tuple[float, float, float] = (0.95, 0.55, 0.15)
COLOR_DATASET: tuple[float, float, float] = (0.45, 0.80, 0.35)
COLOR_RENDER: tuple[float, float, float] = (0.85, 0.30, 0.55)
COLOR_DEFAULT: tuple[float, float, float] = (0.70, 0.70, 0.70)


@dataclass
class RegionTiming:
    """A single closed region with optional children.

    ``duration_ms`` is ``None`` when timestamps were disabled — the region
    only exists for naming. When enabled it is the GPU-side delta in
    milliseconds between the start and end timestamps.
    """

    name: str
    duration_ms: Optional[float]
    children: list["RegionTiming"] = field(default_factory=list)

    def flatten(self, prefix: str = "") -> list[tuple[str, Optional[float]]]:
        """Flatten the tree into ``[(qualified_name, duration_ms), ...]``."""
        path = f"{prefix}/{self.name}" if prefix else self.name
        out: list[tuple[str, Optional[float]]] = [(path, self.duration_ms)]
        for child in self.children:
            out.extend(child.flatten(path))
        return out


@dataclass
class _PendingRegion:
    """Internal: a region currently being built (open or closed-but-unresolved)."""

    name: str
    slot_start: Optional[int]
    slot_end: Optional[int]
    children: list["_PendingRegion"] = field(default_factory=list)


class GpuProfiler:
    """Profiler for slangpy compute and render workloads.

    A single instance is reused across many submits; call :meth:`collect` at
    a natural "frame boundary" (after the work it measures has been
    submitted) to drain the accumulated regions.
    """

    def __init__(
        self,
        device: spy.Device,
        *,
        timestamps_enabled: bool = False,
        max_regions: int = 256,
    ) -> None:
        if max_regions <= 0:
            raise ValueError("max_regions must be > 0")
        self.device = device
        self.timestamps_enabled = bool(timestamps_enabled)
        self._capacity_slots = 2 * int(max_regions)

        self._query_pool: Optional[Any] = None
        self._timestamp_buffer: Optional[Any] = None
        if self.timestamps_enabled:
            self._query_pool = device.create_query_pool(
                type=spy.QueryType.timestamp,
                count=self._capacity_slots,
            )
            # Readback buffer for resolved timestamps. Each slot is uint64.
            # The high-level `QueryPool.get_timestamp_results` helper returns
            # values in seconds, which is fragile to scale; resolving into a
            # buffer and reading uint64 nanoseconds matches the original
            # FragmentRenderer pattern and is unit-stable.
            self._timestamp_buffer = device.create_buffer(
                usage=spy.BufferUsage.none,
                label="GpuProfiler_timestamps",
                size=self._capacity_slots * 8,
            )

        self._next_slot: int = 0
        self._open_stack: list[_PendingRegion] = []
        self._closed_roots: list[_PendingRegion] = []

    # ------------------------------------------------------------------
    # Region API
    # ------------------------------------------------------------------

    @contextmanager
    def region(
        self,
        encoder: Any,
        name: str,
        *,
        color: Optional[tuple[float, float, float]] = None,
    ) -> Iterator[None]:
        """Open a named region on ``encoder`` (CommandEncoder or PassEncoder).

        Always emits a debug-group push/pop. When :attr:`timestamps_enabled`,
        also writes start/end timestamps into the shared query pool and
        records the region in the pending tree.

        The disabled-timestamps path is intentionally a hot fast path: it
        only performs the two debug-group calls, with no allocations or
        bookkeeping. Treat this as the always-on cost — fine to wrap
        thousands of dispatches per frame.
        """
        rgb = color if color is not None else COLOR_DEFAULT
        encoder.push_debug_group(name, spy.float3(*rgb))

        if not self.timestamps_enabled:
            try:
                yield
            finally:
                encoder.pop_debug_group()
            return

        slot_start, slot_end = self._reserve_slot_pair(name)
        encoder.write_timestamp(self._query_pool, slot_start)

        pending = _PendingRegion(name=name, slot_start=slot_start, slot_end=slot_end)
        self._open_stack.append(pending)

        try:
            yield
        finally:
            popped = self._open_stack.pop()
            assert popped is pending, "GpuProfiler region stack corrupted"

            encoder.write_timestamp(self._query_pool, slot_end)

            if self._open_stack:
                self._open_stack[-1].children.append(pending)
            else:
                self._closed_roots.append(pending)

            encoder.pop_debug_group()

    # ------------------------------------------------------------------
    # Readback
    # ------------------------------------------------------------------

    def collect(self) -> list[RegionTiming]:
        """Drain accumulated regions and return their timing tree.

        When timestamps are enabled this blocks on the GPU (via
        ``device.wait()``) and reads back the resolved query pool. With
        timestamps disabled this returns the structural tree built from the
        debug-group calls only (every ``duration_ms`` is ``None``).

        Slot allocation resets after collection so the same profiler can
        be reused for the next batch of submits.
        """
        if not self.timestamps_enabled:
            return []

        if self._open_stack:
            raise RuntimeError(
                "GpuProfiler.collect() called with open regions: "
                f"{[r.name for r in self._open_stack]}"
            )

        pending_roots = self._closed_roots
        self._closed_roots = []

        timestamps_ns: list[int] = []
        used = self._next_slot
        if self.timestamps_enabled and used > 0:
            # Resolve queries into the readback buffer, sync, then view as
            # uint64 nanoseconds. Done via a dedicated single-shot command
            # encoder because the work being measured was submitted on
            # encoders the caller already owned.
            resolve_cmd = self.device.create_command_encoder()
            resolve_cmd.resolve_query(
                query_pool=self._query_pool,
                index=0,
                count=used,
                buffer=self._timestamp_buffer,
                offset=0,
            )
            self.device.submit_command_buffer(resolve_cmd.finish())
            self.device.wait()

            raw = self._timestamp_buffer.to_numpy()
            ticks = raw.view(np.uint64)
            timestamps_ns = ticks[:used].tolist()
        self._next_slot = 0

        return [self._materialize(p, timestamps_ns) for p in pending_roots]

    def reset(self) -> None:
        """Discard pending regions without reading timestamps.

        Useful when an error path makes the timestamp buffer unreliable and
        the caller just wants to start fresh.
        """
        self._open_stack.clear()
        self._closed_roots.clear()
        self._next_slot = 0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _reserve_slot_pair(self, name: str) -> tuple[int, int]:
        if self._next_slot + 2 > self._capacity_slots:
            raise RuntimeError(
                "GpuProfiler ran out of timestamp slots while opening "
                f"region '{name}' (capacity={self._capacity_slots // 2}). "
                "Increase max_regions or call collect() more often."
            )
        slot_start = self._next_slot
        slot_end = self._next_slot + 1
        self._next_slot += 2
        return slot_start, slot_end

    def _materialize(
        self, pending: _PendingRegion, timestamps_ns: list[int]
    ) -> RegionTiming:
        duration_ms: Optional[float] = None
        if (
            self.timestamps_enabled
            and pending.slot_start is not None
            and pending.slot_end is not None
            and pending.slot_end < len(timestamps_ns)
        ):
            start_ns = int(timestamps_ns[pending.slot_start])
            end_ns = int(timestamps_ns[pending.slot_end])
            duration_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
        return RegionTiming(
            name=pending.name,
            duration_ms=duration_ms,
            children=[self._materialize(c, timestamps_ns) for c in pending.children],
        )


def aggregate_region_means(
    trees: list[list[RegionTiming]],
) -> dict[str, dict[str, float]]:
    """Aggregate multiple ``collect()`` results into per-region statistics.

    Returns ``{ qualified_name: {"mean_ms": ..., "min_ms": ..., "max_ms": ...,
    "count": ...} }`` over regions whose duration is not ``None``. Useful for
    reducing many per-frame trees into trial-level summary values.
    """
    import math

    by_name: dict[str, list[float]] = {}
    for tree in trees:
        for root in tree:
            for qualified, duration in root.flatten():
                if duration is None:
                    continue
                by_name.setdefault(qualified, []).append(duration)

    out: dict[str, dict[str, float]] = {}
    for name, samples in by_name.items():
        if not samples:
            continue
        total = math.fsum(samples)
        out[name] = {
            "mean_ms": total / len(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
            "count": float(len(samples)),
        }
    return out
