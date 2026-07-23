"""Archive the SPIR-V that was actually executed, not a re-compile of it.

slangpy exposes no API to read a linked program's target code. The only way to
get the SPIR-V *of the compile whose render times you measured* is Slang's
``dump_intermediates`` link option: pass it to ``Device.load_program`` and Slang
writes ``<prefix><n>.spv`` / ``<prefix><n>.spv-asm`` for every entry point when
the pipeline is created (not at ``load_program`` — codegen is deferred).

That the dumped blob is the one handed to Vulkan is verifiable: with
``enable_compilation_reports=True`` slang-rhi logs a ``cacheSize`` per entry
point, which is the byte size of the target-code blob it created the shader
module from. :class:`CompilationReportCapture` scrapes those log lines (sgl does
not expose ``getCompilationReportList`` to Python) and
:meth:`SpirvCapture.finalize` cross-checks them against the dumped files —
``blob_matches_report`` in the manifest.

Usage sketch::

    reports = CompilationReportCapture.install()      # before the device exists
    device = build_device(..., enable_compilation_reports=True)
    capture = SpirvCapture(out_dir / "spirv", reports=reports)

    renderer = FragmentRenderer(
        device, shader, link_options=capture.link_options("reference", shader)
    )                                                 # .spv appears here
    ...
    capture.finalize(device=device, context={"trial_id": ...})
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import slangpy as spy


MANIFEST_SCHEMA_VERSION = 1

# "Shader program 3: Registered (label: "C:\a.slang:vertex_main, C:\a.slang:fragment_main")"
_RE_REGISTERED = re.compile(
    r"Shader program (?P<id>\d+): Registered \(label: \"(?P<label>.*)\"\)"
)
# "Shader program 3: Creating entry point "fragment_main" took 230.2 ms
#  (compilation: 230.1 ms, slang: 212.1 ms, downstream: 18.1 ms, cached: no, cacheSize: 76236)"
_RE_ENTRY_POINT = re.compile(
    r"Shader program (?P<id>\d+): Creating entry point \"(?P<name>[^\"]+)\" "
    r"took (?P<total>[\d.]+) ms \(compilation: (?P<compilation>[\d.]+) ms, "
    r"slang: (?P<slang>[\d.]+) ms, downstream: (?P<downstream>[\d.]+) ms, "
    r"cached: (?P<cached>yes|no), cacheSize: (?P<cache_size>\d+)\)"
)

_SPIRV_MAGIC = 0x07230203
_OP_ENTRY_POINT = 15
_EXECUTION_MODELS = {
    0: "vertex",
    1: "tessellation_control",
    2: "tessellation_evaluation",
    3: "geometry",
    4: "fragment",
    5: "compute",
}
# "OpEntryPoint Fragment %fragment_main "main"" — the exported SPIR-V name is
# always "main"; the Slang entry point name survives only as a debug name.
_RE_ASM_ENTRY_POINT = re.compile(r"OpEntryPoint\s+(?P<stage>\w+)\s+%(?P<name>\w+)")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _label_sources(label: str) -> set[Path]:
    """Resolved shader paths named in an rhi program label.

    The label is ``"<path>:<entry_point>, <path>:<entry_point>"``. Paths are
    compared resolved because the same shader reaches the renderer sometimes
    relative and sometimes absolute (and on Windows with either separator).
    """
    sources: set[Path] = set()
    for part in label.split(", "):
        raw = part.rsplit(":", 1)[0].strip('"')
        if not raw:
            continue
        try:
            sources.add(Path(raw).resolve())
        except OSError:
            continue
    return sources


class CompilationReportCapture(spy.LoggerOutput):
    """Collect slang-rhi's per-entry-point compilation reports from the log.

    sgl routes them through the global logger under the ``rhi`` module; they only
    appear when the device was created with ``enable_compilation_reports=True``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.programs: dict[int, dict[str, Any]] = {}

    @classmethod
    def install(cls) -> "CompilationReportCapture":
        """Create and register an instance on the global sgl logger."""
        capture = cls()
        spy.Logger.get().add_output(capture)
        return capture

    def write(self, level: Any, name: str, msg: str) -> None:  # noqa: D102
        # A logger callback that raises would surface inside shader compilation,
        # so nothing in here may escape.
        try:
            if name != "rhi":
                return
            match = _RE_REGISTERED.search(msg)
            if match is not None:
                self.programs[int(match["id"])] = {
                    "label": match["label"],
                    "entry_points": [],
                }
                return
            match = _RE_ENTRY_POINT.search(msg)
            if match is not None:
                program = self.programs.setdefault(
                    int(match["id"]), {"label": "", "entry_points": []}
                )
                program["entry_points"].append(
                    {
                        "name": match["name"],
                        "total_ms": float(match["total"]),
                        "compilation_ms": float(match["compilation"]),
                        "slang_ms": float(match["slang"]),
                        "downstream_ms": float(match["downstream"]),
                        "cached": match["cached"] == "yes",
                        "cache_size": int(match["cache_size"]),
                    }
                )
        except Exception:  # noqa: BLE001 — diagnostics must never break compiles
            pass

    def programs_for_source(self, source_path: Path) -> list[dict[str, Any]]:
        """Reports whose program label references *source_path*, in creation order."""
        needle = Path(source_path).resolve()
        return [
            report
            for _, report in sorted(self.programs.items())
            if needle in _label_sources(str(report.get("label", "")))
        ]


def _parse_spirv_entry_point(blob: bytes) -> tuple[str | None, str | None]:
    """Return ``(stage, exported_name)`` from the first OpEntryPoint in *blob*."""
    if len(blob) < 20:
        return None, None
    (magic,) = struct.unpack("<I", blob[:4])
    endian = "<" if magic == _SPIRV_MAGIC else ">"
    if magic != _SPIRV_MAGIC and struct.unpack(">I", blob[:4])[0] != _SPIRV_MAGIC:
        return None, None

    words = struct.unpack(f"{endian}{len(blob) // 4}I", blob[: (len(blob) // 4) * 4])
    i = 5  # skip the 5-word header
    while i < len(words):
        word_count = words[i] >> 16
        opcode = words[i] & 0xFFFF
        if word_count == 0:
            break
        if opcode == _OP_ENTRY_POINT and word_count >= 4:
            stage = _EXECUTION_MODELS.get(words[i + 1])
            name_words = words[i + 3 : i + word_count]
            raw = struct.pack(f"{endian}{len(name_words)}I", *name_words)
            name = raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            return stage, name
        i += word_count
    return None, None


@dataclass
class _Compile:
    """One registered compile: a label, its source shader and its dump prefix."""

    label: str
    source_path: Path
    prefix: Path


@dataclass
class _Kernel:
    stage: str
    entry_point: str
    spv: Path
    spv_asm: Path | None
    index: int


class SpirvCapture:
    """Dump and archive the SPIR-V of every renderer built through it.

    Each :meth:`link_options` call registers one compile under a *label* and
    hands back the Slang link options that make it dump. Compiles sharing a
    source shader (the reference is compiled once for the timing pass and once
    for the evaluation pass) are grouped into a single manifest program named
    after the shortest label, with their SPIR-V hashes compared against each
    other (``recompile_identical``).
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        reports: CompilationReportCapture | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.raw_dir = self.output_dir / "_raw"
        self.reports = reports
        self._compiles: list[_Compile] = []

    def link_options(self, label: str, source_path: Path) -> dict[str, Any]:
        """Register a compile and return the Slang link options that dump it."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.raw_dir / f"{label}__"
        self._compiles.append(
            _Compile(label=label, source_path=Path(source_path), prefix=prefix)
        )
        return {
            "dump_intermediates": True,
            "dump_intermediates_prefix": str(prefix),
        }

    # -- collection -----------------------------------------------------------

    def _collect_kernels(self, compile_: _Compile) -> list[_Kernel]:
        """Pair the ``<prefix><n>.spv`` / ``.spv-asm`` files Slang wrote.

        The counter is process-global and monotonic, so the files of one prefix
        are ordered by it: each ``.spv`` is followed by its disassembly.
        """
        pattern = re.compile(
            rf"^{re.escape(compile_.prefix.name)}(\d+)\.(spv|spv-asm)$"
        )
        indexed: dict[int, dict[str, Path]] = {}
        for path in self.raw_dir.iterdir():
            match = pattern.match(path.name)
            if match is not None:
                indexed.setdefault(int(match[1]), {})[match[2]] = path

        kernels: list[_Kernel] = []
        pending_asm: Path | None = None
        for index in sorted(indexed, reverse=True):
            entry = indexed[index]
            if "spv-asm" in entry:
                pending_asm = entry["spv-asm"]
                continue
            spv = entry["spv"]
            stage, _ = _parse_spirv_entry_point(spv.read_bytes())
            entry_point = ""
            if pending_asm is not None:
                asm_match = _RE_ASM_ENTRY_POINT.search(
                    pending_asm.read_text(errors="replace")
                )
                if asm_match is not None:
                    entry_point = asm_match["name"]
                    stage = stage or asm_match["stage"].lower()
            kernels.append(
                _Kernel(
                    stage=stage or f"stage{index}",
                    entry_point=entry_point,
                    spv=spv,
                    spv_asm=pending_asm,
                    index=index,
                )
            )
            pending_asm = None
        kernels.sort(key=lambda k: k.index)
        return kernels

    def _group_compiles(self) -> dict[str, list[_Compile]]:
        """Group registered compiles by source shader; key = shortest label."""
        by_source: dict[Path, list[_Compile]] = {}
        for compile_ in self._compiles:
            by_source.setdefault(compile_.source_path.resolve(), []).append(compile_)
        groups: dict[str, list[_Compile]] = {}
        for compiles in by_source.values():
            name = min((c.label for c in compiles), key=len)
            groups[name] = compiles
        return groups

    def finalize(
        self,
        *,
        device: spy.Device | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Rename the dumps into place, copy sources and write ``manifest.json``."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        programs: list[dict[str, Any]] = []

        for name, compiles in self._group_compiles().items():
            per_compile = [(c, self._collect_kernels(c)) for c in compiles]
            per_compile = [(c, k) for c, k in per_compile if k]
            if not per_compile:
                continue

            # The archived copy comes from the first compile; the others only
            # need their hashes to confirm the compile is reproducible.
            primary_compile, primary_kernels = per_compile[0]
            digests = [
                [_sha256(k.spv.read_bytes()) for k in kernels]
                for _, kernels in per_compile
            ]
            recompile_identical = all(d == digests[0] for d in digests)

            source = Path(primary_compile.source_path)
            source_copy = self.output_dir / f"{name}.slang"
            source_bytes = source.read_bytes()
            source_copy.write_bytes(source_bytes)

            reports = self.reports.programs_for_source(source) if self.reports else []
            primary_report = reports[0] if reports else None

            kernels_payload: list[dict[str, Any]] = []
            for position, kernel in enumerate(primary_kernels):
                spv_name = f"{name}.{kernel.stage}.spv"
                spv_path = self.output_dir / spv_name
                blob = kernel.spv.read_bytes()
                spv_path.write_bytes(blob)
                asm_name: str | None = None
                if kernel.spv_asm is not None:
                    asm_name = f"{spv_name}-asm"
                    (self.output_dir / asm_name).write_bytes(
                        kernel.spv_asm.read_bytes()
                    )

                report_entry: dict[str, Any] | None = None
                if primary_report is not None:
                    entry_points = primary_report["entry_points"]
                    match = next(
                        (e for e in entry_points if e["name"] == kernel.entry_point),
                        entry_points[position]
                        if position < len(entry_points)
                        else None,
                    )
                    report_entry = match

                kernels_payload.append(
                    {
                        "stage": kernel.stage,
                        "entry_point": kernel.entry_point,
                        "spv": spv_name,
                        "spv_asm": asm_name,
                        "bytes": len(blob),
                        "sha256": digests[0][position],
                        "compilation_report": report_entry,
                        # The blob slang-rhi built the Vulkan shader module from
                        # had exactly this many bytes — proof the archived SPIR-V
                        # is the executed one, not a re-compile.
                        "blob_matches_report": (
                            report_entry is not None
                            and int(report_entry["cache_size"]) == len(blob)
                        ),
                    }
                )

            programs.append(
                {
                    "name": name,
                    "source": {
                        "path": str(source.resolve()),
                        "file": source_copy.name,
                        "sha256": _sha256(source_bytes),
                    },
                    "kernels": kernels_payload,
                    "compiles": [
                        {
                            "label": c.label,
                            "kernel_sha256": digest,
                            "compilation_report": (
                                reports[i] if i < len(reports) else None
                            ),
                        }
                        for i, ((c, _), digest) in enumerate(zip(per_compile, digests))
                    ],
                    "recompile_identical": recompile_identical,
                }
            )

        manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA_VERSION,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "slangpy_version": getattr(spy, "__version__", None),
            "capture_method": (
                "slang link option dump_intermediates, emitted during pipeline "
                "creation — the same target code slang-rhi created the shader "
                "modules from (cross-checked against the compilation report's "
                "cacheSize)"
            ),
            "device": (
                {
                    "adapter_name": device.info.adapter_name,
                    "api_name": device.info.api_name,
                }
                if device is not None
                else None
            ),
            "context": dict(context or {}),
            "programs": programs,
        }
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        shutil.rmtree(self.raw_dir, ignore_errors=True)
        return manifest


__all__ = ["CompilationReportCapture", "SpirvCapture", "MANIFEST_SCHEMA_VERSION"]
