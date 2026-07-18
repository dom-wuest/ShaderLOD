"""Onscreen viewer for trained candidates (trials) of an optimization run.

Renders a trial's persisted inference shader (MLP / LUT / SR) into a window,
lets you switch between all trials of a run, and pause at a fixed ``iTime``.
Built for two jobs: eyeballing optimized surrogate shaders, and analyzing a
single frame in **Nsight Graphics (GPU Trace)**.

The list also holds a ``[REFERENCE]`` entry (index 0, or ``--reference``) that
renders the run's canonical shader — the ground truth the surrogates are trained
to replace. It is rendered in the same window, at the same resolution, under the
same region name as the candidates, so a reference capture and a candidate
capture differ only in which entry was selected.

Each render pass is wrapped in a named GPU debug-group region (``--region-name``,
default ``candidate_render``) that Nsight keys off to label and select the pass
in a GPU Trace capture. Pause at a fixed time, hide the overlay (``H``) for a
clean frame, then capture in Nsight.

This reuses the replay stack: :func:`visualization.run_context.load_run_render_context`
resolves the per-trial inference shader + shader config, and
:func:`visualization.surrogates.load_surrogate` attaches the backend's GPU
artifact (MLP weights / LUT buffer; SR is inlined into the shader). The reference
mirrors :func:`visualization.replay_video.build_canonical_renderer`: the canonical
shader path, no surrogate. Trial enumeration + metrics come from
:func:`run_data.run.load_run`.

Controls:
  ESC         Exit
  SPACE       Pause / resume iTime
  R           Reset iTime (to --time if given, else 0)
  LEFT/RIGHT  Previous / next entry (iTime + paused state are preserved)
  H           Hide / show the info overlay (clean frame for Nsight capture)
  T           Toggle GPU-timestamp frametime readback

Usage:
    uv run tools/view_candidate.py RUN_DIR [options]

Examples:
    uv run tools/view_candidate.py output/runs/AbC_..._922d
    uv run tools/view_candidate.py output/runs/AbC_..._922d --trial trial_0003 --time 3.0
    uv run tools/view_candidate.py output/runs/AbC_..._922d --reference --time 3.0
    uv run tools/view_candidate.py output/runs/AbC_..._922d --list
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import slangpy as spy

# Importing the surrogate loaders (which import rtxns / lut_buffer) before
# build_device ensures create_spy_device auto-adds their shader include paths.
from common.GpuProfiler import GpuProfiler
from pipeline.runtime import build_device
from pipeline.shader_check import validate_shader_assets
from renderer.Renderer import FragmentRenderer
from run_data.models import TrialData
from run_data.run import load_run
from shader_cfg.ShaderConfig import ShaderConfig
from shader_cfg.ShaderConfigUtils import create_renderer_from_config
from visualization.run_context import (
    RunRenderContext,
    load_run_render_context,
    resolve_run_render_size,
)
from visualization.surrogates import load_surrogate

_BACKEND_LABEL = {"mlp": "MLP", "lut": "LUT", "pysr": "SR"}

_REFERENCE_LABEL = "[REFERENCE]  canonical"


def _backend_label(backend: str) -> str:
    return _BACKEND_LABEL.get(backend.strip().lower(), backend.upper())


def _trial_summary_line(trial: TrialData) -> str:
    """One-line label for a trial: id, error, speedup (when available)."""
    parts = [trial.trial_id]
    if trial.error_mean is not None:
        metric = trial.metric_name or "err"
        parts.append(f"{metric}={trial.error_mean:.4g}")
    if trial.speedup_ratio is not None:
        parts.append(f"{trial.speedup_ratio:.2f}x")
    if trial.status and trial.status != "succeeded":
        parts.append(f"[{trial.status}]")
    return "  ".join(parts)


@dataclass(frozen=True)
class ViewerEntry:
    """One selectable item: a trial's candidate, or the canonical reference."""

    label: str
    trial: Optional[TrialData]  # None => the run's canonical reference shader

    @property
    def is_reference(self) -> bool:
        return self.trial is None


def build_entries(trials: List[TrialData]) -> List[ViewerEntry]:
    """The reference first, then one entry per trial."""
    entries = [ViewerEntry(_REFERENCE_LABEL, None)]
    entries.extend(ViewerEntry(_trial_summary_line(t), t) for t in trials)
    return entries


def _load_reference_timing(run_dir: Path) -> str:
    """The pipeline's reference render time from ``reference_eval_report.json``.

    Reported *with its resolution*: the pipeline measures the reference at the
    run's performance resolution, which is usually not the correctness
    resolution this viewer defaults to — without the resolution the number
    invites a bogus comparison against the live GPU-timestamp readout.
    """
    try:
        raw = (run_dir / "reference_eval_report.json").read_text(encoding="utf-8")
        report = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return "—"

    mean_ms = report.get("time_ms_mean")
    if not isinstance(mean_ms, (int, float)):
        return "—"

    resolution = report.get("resolution")
    if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
        return f"{mean_ms:.3f} ms @ {int(resolution[0])}x{int(resolution[1])}"
    return f"{mean_ms:.3f} ms"


class CandidateViewerApp:
    def __init__(
        self,
        run_dir: Path,
        *,
        entries: List[ViewerEntry],
        backend: str,
        run_id: str,
        shader_id: str,
        shader_config: ShaderConfig,
        shader_dir: Path,
        initial_index: int,
        width: int,
        height: int,
        start_time: float,
        start_paused: bool,
        iframe: int,
        region_name: str,
        gpu_timing: bool,
    ) -> None:
        self.run_dir = run_dir
        self.entries = entries
        self.backend = backend
        self.run_id = run_id
        self.shader_id = shader_id
        self.width = width
        self.height = height
        self.iframe = iframe
        self.region_name = region_name

        # The canonical (reference) shader: resolved once, and deliberately not
        # via a trial context — the reference must stay viewable even when a
        # trial's inference shader is missing, or when there are no trials.
        self.shader_config = shader_config
        self.canonical_shader_path = shader_config.get_slang_path()
        self.reference_timing = _load_reference_timing(run_dir)

        # Playback state (preserved across trial switches).
        self.reset_time = start_time
        self.time = start_time
        self.paused = start_paused
        self.frame_count = 0
        self.mouse_pos = spy.float2(0.0, 0.0)
        self.mouse_click_pos = spy.float2(0.0, 0.0)
        self.mouse_down = False

        # Timing display.
        self.gpu_timing_enabled = gpu_timing
        self.gpu_ms = 0.0
        self.fps_avg = 0.0

        # Overlay visibility (H toggles; hidden = clean frame for Nsight).
        self.show_overlay = True

        # Entry state.
        self.current_index = -1
        self.current_ctx: Optional[RunRenderContext] = None
        self.renderer: Optional[FragmentRenderer] = None
        self.load_error: Optional[str] = None

        self.window = spy.Window(
            width=width, height=height, title="Candidate Viewer", resizable=True
        )

        # One device with include paths covering the slangtoy dir (the canonical
        # shader and anything it imports), the run's generated shaders, and every
        # trial dir so any entry compiles.
        include_paths: List[Path] = [shader_dir, run_dir / "shaders"]
        include_paths.extend(e.trial.trial_dir for e in entries if e.trial is not None)
        self.device = build_device(include_paths=include_paths)

        self.surface = self.device.create_surface(self.window)
        self.surface.configure(
            width=self.window.width, height=self.window.height, vsync=False
        )

        # Timestamp-enabled profiler for the live GPU frametime, plus a
        # markers-only profiler used when timing is toggled off (still emits the
        # named Nsight debug-group region, no per-frame readback/sync).
        self._timing_profiler = GpuProfiler(
            self.device, timestamps_enabled=True, max_regions=1
        )
        self._markers_profiler = GpuProfiler(self.device, timestamps_enabled=False)

        self.ui = spy.ui.Context(self.device)
        self._build_ui()

        self.window.on_keyboard_event = self._on_keyboard_event
        self.window.on_mouse_event = self._on_mouse_event
        self.window.on_resize = self._on_resize

        # Sync the ListBox selection to the requested initial entry so the
        # render loop's ``value != current_index`` check does not immediately
        # reload entry 0 and override ``--trial`` / ``--reference``.
        self._trial_list.value = initial_index
        self._load_entry(initial_index)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        screen = self.ui.screen
        panel_w = 360.0

        list_win = spy.ui.Window(screen, "Trials", size=spy.float2(panel_w, 260))
        list_win.position = spy.float2(10, 10)
        items = [e.label for e in self.entries]
        self._trial_list = spy.ui.ListBox(
            list_win, "##trials", items=items, value=0, height_in_items=12
        )

        info_win = spy.ui.Window(screen, "Candidate", size=spy.float2(panel_w, 200))
        info_win.position = spy.float2(10, 280)
        self._ui_run = spy.ui.Text(info_win, "Run: —")
        self._ui_shader = spy.ui.Text(info_win, "Shader: —")
        self._ui_backend = spy.ui.Text(info_win, "Backend: —")
        self._ui_trial = spy.ui.Text(info_win, "Trial: —")
        self._ui_metrics = spy.ui.Text(info_win, "Metrics: —")
        self._ui_res = spy.ui.Text(info_win, "Resolution: —")
        self._ui_error = spy.ui.Text(info_win, "")

        play_win = spy.ui.Window(screen, "Playback", size=spy.float2(panel_w, 130))
        play_win.position = spy.float2(10, 490)
        self._ui_time = spy.ui.Text(play_win, "iTime: 0.000 s  (paused)")
        self._ui_fps = spy.ui.Text(play_win, "FPS: 0")
        self._ui_gpu = spy.ui.Text(play_win, "GPU render: — ms")
        spy.ui.Button(play_win, "Pause", callback=self._cmd_pause)
        spy.ui.Button(play_win, "Continue", callback=self._cmd_continue)
        spy.ui.Button(play_win, "Reset", callback=self._cmd_reset)

    # ------------------------------------------------------------------
    # Playback commands
    # ------------------------------------------------------------------

    def _cmd_pause(self) -> None:
        self.paused = True

    def _cmd_continue(self) -> None:
        self.paused = False

    def _cmd_reset(self) -> None:
        self.time = self.reset_time
        self.frame_count = 0

    def _active_profiler(self) -> GpuProfiler:
        return (
            self._timing_profiler if self.gpu_timing_enabled else self._markers_profiler
        )

    # ------------------------------------------------------------------
    # Entry loading
    # ------------------------------------------------------------------

    def _build_reference_renderer(self) -> FragmentRenderer:
        """The run's canonical shader, with no surrogate attached.

        Mirrors :func:`visualization.replay_video.build_canonical_renderer`: the
        canonical shader hardcodes the real subroutine, so there is no GPU
        artifact to bind (and no ``load_surrogate`` backend for it).
        """
        return create_renderer_from_config(
            self.device,
            self.shader_config,
            self.width,
            self.height,
            slang_path_override=self.canonical_shader_path,
        )

    def _build_trial_renderer(
        self, trial: TrialData
    ) -> tuple[FragmentRenderer, RunRenderContext]:
        ctx = load_run_render_context(
            self.run_dir,
            trial_id=trial.trial_id,
            render_width=self.width,
            render_height=self.height,
        )
        renderer = create_renderer_from_config(
            self.device,
            ctx.shader_config,
            self.width,
            self.height,
            slang_path_override=ctx.inference_shader_path,
        )
        surrogate = load_surrogate(
            ctx.backend, device=self.device, trial_dir=ctx.trial_dir
        )
        surrogate.attach(renderer)
        return renderer, ctx

    def _load_entry(self, index: int) -> None:
        index %= len(self.entries)
        if index == self.current_index:
            return

        if self.renderer is not None:
            self.device.wait()
            self.renderer.cleanup()
            self.renderer = None

        # Timing bookkeeping must not carry across a renderer swap.
        self._timing_profiler.reset()

        self.current_index = index
        entry = self.entries[index]
        name = "reference" if entry.is_reference else entry.trial.trial_id

        try:
            ctx: Optional[RunRenderContext] = None
            if entry.is_reference:
                renderer = self._build_reference_renderer()
                title = "REFERENCE [canonical]"
            else:
                renderer, ctx = self._build_trial_renderer(entry.trial)
                title = f"{entry.trial.trial_id} [{_backend_label(ctx.backend)}]"

            # Same region name for both, so one Nsight filter selects the pass
            # in a reference capture and a candidate capture alike.
            renderer.set_profiler(self._active_profiler(), region_name=self.region_name)

            self.renderer = renderer
            self.current_ctx = ctx  # None for the reference: it has no trial ctx
            self.load_error = None
            self.window.title = f"Candidate Viewer  |  {self.run_id}  |  {title}"
        except Exception as exc:  # compile / attach / missing shader
            self.renderer = None
            self.current_ctx = None
            self.load_error = str(exc)
            self.window.title = f"Candidate Viewer  |  ERROR: {name}"
            print(f"Failed to load {name}: {exc}", file=sys.stderr)

        self._refresh_overlay()

    def _refresh_overlay(self) -> None:
        entry = self.entries[self.current_index]
        position = f"({self.current_index + 1}/{len(self.entries)})"
        self._ui_run.text = f"Run: {self.run_id}"
        self._ui_shader.text = f"Shader: {self.shader_id}"

        if entry.is_reference:
            self._ui_backend.text = "Backend: canonical (ground truth)"
            self._ui_trial.text = f"Trial: REFERENCE  {position}"
            self._ui_metrics.text = f"reference (pipeline): {self.reference_timing}"
        else:
            trial = entry.trial
            self._ui_backend.text = f"Backend: {_backend_label(self.backend)}"
            self._ui_trial.text = f"Trial: {trial.trial_id}  {position}"
            metric = trial.metric_name or "error"
            err = f"{trial.error_mean:.6g}" if trial.error_mean is not None else "—"
            spd = (
                f"{trial.speedup_ratio:.3f}x"
                if trial.speedup_ratio is not None
                else "—"
            )
            self._ui_metrics.text = f"{metric}={err}   speedup={spd}"

        self._ui_res.text = f"Resolution: {self.width} x {self.height}"
        self._ui_error.text = (
            f"Load error: {self.load_error}" if self.load_error else ""
        )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_keyboard_event(self, event: spy.KeyboardEvent) -> None:
        if self.ui.handle_keyboard_event(event):
            return
        if event.type != spy.KeyboardEventType.key_press:
            return
        if event.key == spy.KeyCode.escape:
            self.window.close()
        elif event.key == spy.KeyCode.space:
            self.paused = not self.paused
        elif event.key == spy.KeyCode.r:
            self._cmd_reset()
        elif event.key == spy.KeyCode.h:
            self.show_overlay = not self.show_overlay
        elif event.key == spy.KeyCode.t:
            self._toggle_gpu_timing()
        elif event.key == spy.KeyCode.right:
            self._select_entry(self.current_index + 1)
        elif event.key == spy.KeyCode.left:
            self._select_entry(self.current_index - 1)

    def _select_entry(self, index: int) -> None:
        index %= len(self.entries)
        self._trial_list.value = index
        self._load_entry(index)

    def _toggle_gpu_timing(self) -> None:
        self.gpu_timing_enabled = not self.gpu_timing_enabled
        self._timing_profiler.reset()
        if self.renderer is not None:
            self.renderer.set_profiler(
                self._active_profiler(), region_name=self.region_name
            )
        if not self.gpu_timing_enabled:
            self.gpu_ms = 0.0

    def _on_mouse_event(self, event: spy.MouseEvent) -> None:
        if self.ui.handle_mouse_event(event):
            return
        if event.type == spy.MouseEventType.move:
            self.mouse_pos = event.pos
        elif event.type == spy.MouseEventType.button_down:
            if event.button == spy.MouseButton.left:
                self.mouse_down = True
                self.mouse_click_pos = event.pos
                self.mouse_pos = event.pos
        elif event.type == spy.MouseEventType.button_up:
            if event.button == spy.MouseButton.left:
                self.mouse_down = False

    def _on_resize(self, width: int, height: int) -> None:
        self.device.wait()
        if width > 0 and height > 0:
            self.width = width
            self.height = height
            self.surface.configure(width=width, height=height, vsync=False)
            if self.renderer:
                self.renderer.resize(width, height)
        else:
            self.surface.unconfigure()

    # ------------------------------------------------------------------
    # Render loop
    # ------------------------------------------------------------------

    def _uniforms(self) -> dict:
        w = self.renderer.width if self.renderer else self.width
        h = self.renderer.height if self.renderer else self.height
        mx = self.mouse_pos.x if self.mouse_down else self.mouse_click_pos.x
        my = self.mouse_pos.y if self.mouse_down else self.mouse_click_pos.y
        cx = self.mouse_click_pos.x if self.mouse_down else -abs(self.mouse_click_pos.x)
        cy = self.mouse_click_pos.y if self.mouse_down else -abs(self.mouse_click_pos.y)
        return {
            "iTime": self.time,
            "iFrame": self.iframe,
            "iResolution": spy.float3(float(w), float(h), 1.0),
            "iMouse": spy.float4(float(mx), float(my), float(cx), float(cy)),
        }

    def _collect_gpu_ms(self) -> None:
        # Must be called once per frame while timestamps are enabled: the shared
        # query pool holds a single region pair and collect() resets it.
        trees = self._timing_profiler.collect()
        for root in trees:
            if root.name == self.region_name and root.duration_ms is not None:
                self.gpu_ms = (
                    root.duration_ms
                    if self.gpu_ms <= 0.0
                    else 0.9 * self.gpu_ms + 0.1 * root.duration_ms
                )
                return

    def run(self) -> None:
        print(
            "Controls: ESC=exit  SPACE=pause  R=reset  LEFT/RIGHT=prev/next entry  "
            "H=toggle overlay  T=toggle GPU timing"
        )

        timer = spy.Timer()

        while not self.window.should_close():
            self.window.process_events()

            selected = self._trial_list.value
            if selected != self.current_index:
                self._load_entry(selected)

            elapsed = timer.elapsed_s()
            timer.reset()
            if not self.paused:
                self.time += elapsed
            self.fps_avg = 0.95 * self.fps_avg + 0.05 * (
                1.0 / elapsed if elapsed > 0 else 0.0
            )

            if self.show_overlay and self.frame_count % 5 == 0:
                self._update_playback_text()

            if not self.surface.config:
                continue
            surface_texture = self.surface.acquire_next_image()
            if not surface_texture:
                continue

            if self.show_overlay:
                self.ui.begin_frame(surface_texture.width, surface_texture.height)

            if self.renderer is not None:
                self.renderer.render(self._uniforms())

            command_encoder = self.device.create_command_encoder()
            if self.renderer is not None:
                command_encoder.blit(surface_texture, self.renderer.render_texture)

            if self.show_overlay:
                self.ui.end_frame(surface_texture, command_encoder)
            self.device.submit_command_buffer(command_encoder.finish())
            del surface_texture
            self.surface.present()

            if self.renderer is not None and self.gpu_timing_enabled:
                self._collect_gpu_ms()

            self.frame_count += 1

    def _update_playback_text(self) -> None:
        state = "paused" if self.paused else "playing"
        self._ui_time.text = f"iTime: {self.time:.3f} s  ({state})"
        self._ui_fps.text = f"FPS: {self.fps_avg:.1f}"
        if self.gpu_timing_enabled:
            self._ui_gpu.text = f"GPU render: {self.gpu_ms:.3f} ms"
        else:
            self._ui_gpu.text = "GPU render: (timing off — press T)"

    def cleanup(self) -> None:
        if self.renderer:
            self.device.wait()
            self.renderer.cleanup()


# ------------------------------------------------------------------
# Entry enumeration + entry point
# ------------------------------------------------------------------


def _resolve_initial_index(
    entries: List[ViewerEntry], requested: Optional[str], reference: bool
) -> int:
    if reference:
        return 0
    if requested is None:
        # Default to the first trial, not the reference at index 0, so plain
        # `view_candidate.py RUN_DIR` still opens on a candidate.
        return 1 if len(entries) > 1 else 0
    for i, e in enumerate(entries):
        if e.trial is not None and e.trial.trial_id == requested:
            return i
    available = ", ".join(e.trial.trial_id for e in entries if e.trial is not None)
    raise SystemExit(
        f"ERROR: trial '{requested}' not found. Available trials: {available}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="View a run's trained candidates onscreen (for Nsight Graphics).",
    )
    parser.add_argument("run_dir", type=Path, help="Path to the run directory.")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument(
        "--trial",
        type=str,
        default=None,
        help="Trial id shown first (default: first enumerated trial).",
    )
    initial.add_argument(
        "--reference",
        action="store_true",
        help="Start on the reference (canonical) shader instead of a trial. It is "
        "always selectable as the first list entry; this only picks it first.",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Initial iTime; the view starts PAUSED here (resume with SPACE). "
        "Default: 0.0, playing.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Window/render width (default: the run's eval resolution).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Window/render height (default: the run's eval resolution).",
    )
    parser.add_argument(
        "--iframe",
        type=int,
        default=0,
        help="Fixed iFrame uniform for reproducible captures (default: 0).",
    )
    parser.add_argument(
        "--region-name",
        type=str,
        default="candidate_render",
        help="GPU debug-group name for the candidate render pass "
        "(shown in Nsight GPU Trace). Default: candidate_render.",
    )
    parser.add_argument(
        "--no-gpu-timing",
        action="store_true",
        help="Disable per-frame GPU-timestamp readback (avoids per-frame GPU "
        "sync; the named Nsight region is still emitted). Toggle at runtime with T.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the available trials and exit (no window).",
    )
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"ERROR: run dir not found: {run_dir}", file=sys.stderr)
        return 2

    run_data = load_run(run_dir)
    trials = run_data.trials
    entries = build_entries(trials)

    if args.list:
        print(
            f"Run {run_data.run_id}  shader={run_data.shader_id}  "
            f"backend={_backend_label(run_data.backend)}  ({len(trials)} trials)"
        )
        for i, e in enumerate(entries):
            trial_id = e.trial.trial_id if e.trial is not None else None
            marker = " *" if trial_id and trial_id == run_data.best_trial_id else "  "
            print(f"{marker}[{i}] {e.label}")
        return 0

    # A run with no trials (e.g. a failed sweep) is still worth opening: the
    # reference entry does not depend on any trial.
    if not trials:
        print(f"No trials found in {run_dir} — showing the reference only.")
        args.reference = True

    initial_index = _resolve_initial_index(entries, args.trial, args.reference)

    # Default window size = the run's eval resolution (correctness_resolution or
    # render size); --width/--height override. Resolved without a trial context
    # so it also works for a reference-only run.
    width, height = resolve_run_render_size(
        run_dir, render_width=args.width, render_height=args.height
    )

    # Fails fast with a clear message if the slangtoy dir / shader.json / media
    # are missing, before a window is opened.
    shader_config, shader_dir = validate_shader_assets(run_data.shader_id)

    start_time = args.time if args.time is not None else 0.0
    start_paused = args.time is not None

    app = CandidateViewerApp(
        run_dir,
        entries=entries,
        backend=run_data.backend,
        run_id=run_data.run_id,
        shader_id=run_data.shader_id,
        shader_config=shader_config,
        shader_dir=shader_dir,
        initial_index=initial_index,
        width=width,
        height=height,
        start_time=start_time,
        start_paused=start_paused,
        iframe=args.iframe,
        region_name=args.region_name,
        gpu_timing=not args.no_gpu_timing,
    )
    try:
        app.run()
    finally:
        app.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
