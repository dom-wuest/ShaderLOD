"""
Slangtoy Browser - Interactive viewer with a shader-selection list and info panel.

Scans the slangtoys/ directory, shows all available shaders in a list, and lets
you switch between them while the window is open.

Controls:
  ESC        - Exit
  SPACE      - Pause/Resume
  LEFT/RIGHT - Previous/Next shader
  R          - Reset iTime
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import slangpy as spy


from common.DeviceUtils import create_spy_device
from renderer.Renderer import FragmentRenderer
from shader_cfg.ShaderConfig import ShaderConfig, load_shader_config
from shader_cfg.ShaderConfigUtils import create_renderer_from_config

_CFG_PATH = Path(__file__).with_suffix(".cfg.json")
_CFG_DEFAULTS = {"width": 1280, "height": 720}


def _load_window_cfg() -> dict:
    if _CFG_PATH.exists():
        try:
            with _CFG_PATH.open(encoding="utf-8") as f:
                data = json.load(f)
            return {**_CFG_DEFAULTS, **data}
        except Exception:
            pass
    return dict(_CFG_DEFAULTS)


def _save_window_cfg(width: int, height: int) -> None:
    try:
        with _CFG_PATH.open("w", encoding="utf-8") as f:
            json.dump({"width": width, "height": height}, f, indent=2)
    except Exception as e:
        print(f"Warning: could not save window config: {e}")


def _scan_slangtoys(slangtoys_dir: Path) -> List[Tuple[str, str, Path]]:
    """Return list of (shader_id, shader_name, config_path) sorted by id."""
    entries: List[Tuple[str, str, Path]] = []
    if not slangtoys_dir.exists():
        return entries
    for child in sorted(slangtoys_dir.iterdir()):
        config_path = child / "shader.json"
        if not config_path.exists():
            continue
        try:
            with config_path.open(encoding="utf-8") as f:
                data = json.load(f)
            info = data.get("info", {})
            shader_id = str(info.get("id", child.name))
            shader_name = str(info.get("name", child.name))
        except Exception:
            shader_id = child.name
            shader_name = child.name
        entries.append((shader_id, shader_name, config_path))
    return entries


class SlangtoyBrowserApp:
    def __init__(
        self,
        slangtoys_dir: Path,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.slangtoys_dir = slangtoys_dir
        self.shaders = _scan_slangtoys(slangtoys_dir)
        if not self.shaders:
            raise RuntimeError(f"No slangtoys found in {slangtoys_dir}")

        self.window = spy.Window(
            width=width, height=height, title="Slangtoy Browser", resizable=True
        )

        # Include all slangtoy dirs so the compiler can find shader files for any shader.
        include_paths = [
            Path(__file__).parent,
            *[cfg.parent for _, _, cfg in self.shaders],
        ]
        self.device = create_spy_device(
            include_paths=include_paths, enable_debug_layers=False
        )

        self.surface = self.device.create_surface(self.window)
        self.surface.configure(
            width=self.window.width, height=self.window.height, vsync=False
        )

        # Playback state
        self.paused = False
        self.frame_count = 0
        self.time = 0.0
        self.mouse_pos = spy.float2(0.0, 0.0)
        self.mouse_click_pos = spy.float2(0.0, 0.0)
        self.mouse_down = False

        # Shader state
        self.current_index = -1
        self.current_config: Optional[ShaderConfig] = None
        self.renderer: Optional[FragmentRenderer] = None

        # UI
        self.ui = spy.ui.Context(self.device)
        self._build_ui()

        # Event handlers (after UI is built)
        self.window.on_keyboard_event = self._on_keyboard_event
        self.window.on_mouse_event = self._on_mouse_event
        self.window.on_resize = self._on_resize

        # Load first shader
        self._load_shader(0)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        screen = self.ui.screen
        panel_w = 340.0

        # --- Shader list ---
        list_win = spy.ui.Window(
            screen, "Slangtoy Browser", size=spy.float2(panel_w, 280)
        )
        list_win.position = spy.float2(10, 10)

        items = [f"{sid}  {name}" for sid, name, _ in self.shaders]
        self._shader_list = spy.ui.ListBox(
            list_win, "##shaders", items=items, value=0, height_in_items=12
        )

        # --- Info panel ---
        info_win = spy.ui.Window(screen, "Shader Info", size=spy.float2(panel_w, 280))
        info_win.position = spy.float2(10, 300)

        self._ui_id = spy.ui.Text(info_win, "ID: —")
        self._ui_name = spy.ui.Text(info_win, "Name: —")
        self._ui_author = spy.ui.Text(info_win, "Author: —")
        self._ui_passes = spy.ui.Text(info_win, "Passes: —")
        spy.ui.Text(info_win, " ")  # spacer

        self._ui_channels_label = spy.ui.Text(info_win, "Image-pass channels:")
        self._ui_ch: List[spy.ui.Text] = [
            spy.ui.Text(info_win, f"  ch{i}: —") for i in range(4)
        ]
        spy.ui.Text(info_win, " ")  # spacer

        self._ui_all_passes_label = spy.ui.Text(info_win, "All passes:")
        self._ui_pass_lines: List[spy.ui.Text] = [
            spy.ui.Text(info_win, "") for _ in range(6)
        ]
        spy.ui.Text(info_win, " ")
        self._ui_warning = spy.ui.Text(info_win, "")

        # --- Playback controls ---
        play_win = spy.ui.Window(screen, "Playback", size=spy.float2(panel_w, 130))
        play_win.position = spy.float2(10, 590)

        self._ui_time = spy.ui.Text(play_win, "iTime: 0.000 s")
        self._ui_fps = spy.ui.Text(play_win, "FPS: 0")
        spy.ui.Button(play_win, "Pause", callback=self._cmd_pause)
        spy.ui.Button(play_win, "Continue", callback=self._cmd_continue)
        spy.ui.Button(play_win, "Reset", callback=self._cmd_reset)
        self._ui_status = spy.ui.Text(play_win, "")

    # ------------------------------------------------------------------
    # Playback commands (called by UI buttons)
    # ------------------------------------------------------------------

    def _cmd_pause(self) -> None:
        self.paused = True

    def _cmd_continue(self) -> None:
        self.paused = False

    def _cmd_reset(self) -> None:
        self.time = 0.0
        self.frame_count = 0

    # ------------------------------------------------------------------
    # Shader loading
    # ------------------------------------------------------------------

    def _load_shader(self, index: int) -> None:
        if index == self.current_index:
            return

        # Tear down old renderer
        if self.renderer is not None:
            self.device.wait()
            self.renderer.cleanup()
            self.renderer = None

        self.current_index = index
        self.time = 0.0
        self.frame_count = 0

        shader_id, shader_name, config_path = self.shaders[index]

        try:
            config = load_shader_config(config_path)
            self.current_config = config
            self.renderer = create_renderer_from_config(
                device=self.device,
                config=config,
                width=self.window.width,
                height=self.window.height,
            )
            self.window.title = (
                f"Slangtoy Browser  |  {config.shader_id} – {config.shader_name}"
            )
            self._ui_status.text = f"Loaded: {shader_id}"
            self._refresh_info_panel(error=None)
        except Exception as exc:
            self.current_config = None
            self.window.title = f"Slangtoy Browser  |  ERROR: {shader_id}"
            self._ui_status.text = f"Load error: {exc}"
            self._refresh_info_panel(error=str(exc))

    def _refresh_info_panel(self, error: Optional[str]) -> None:
        config = self.current_config

        if config is None or error:
            self._ui_id.text = "ID: (failed to load)"
            self._ui_name.text = "Name: —"
            self._ui_author.text = "Author: —"
            self._ui_passes.text = "Passes: —"
            for w in self._ui_ch:
                w.text = ""
            self._ui_channels_label.text = ""
            for w in self._ui_pass_lines:
                w.text = ""
            self._ui_all_passes_label.text = ""
            self._ui_warning.text = f"Error: {error}" if error else ""
            return

        self._ui_id.text = f"ID: {config.shader_id}"
        self._ui_name.text = f"Name: {config.shader_name}"
        self._ui_author.text = f"Author: {config.username or '—'}"
        self._ui_passes.text = f"Passes: {len(config.renderpasses)}"

        # Per-channel info for the image pass
        self._ui_channels_label.text = "Image-pass channels:"
        image_inputs = config.get_inputs_for_pass()
        ch_by_idx = {inp.channel: inp for inp in image_inputs}
        for i, widget in enumerate(self._ui_ch):
            if i in ch_by_idx:
                inp = ch_by_idx[i]
                src_str = str(inp.src)
                src_short = ("…" + src_str[-28:]) if len(src_str) > 30 else src_str
                widget.text = (
                    f"  ch{i}: {inp.ctype}"
                    f"  [{inp.sampler.filter}/{inp.sampler.wrap}]"
                    f"  {src_short}"
                )
            else:
                widget.text = f"  ch{i}: (unused)"

        # All render passes summary
        self._ui_all_passes_label.text = "All passes:"
        passes = config.renderpasses
        for i, widget in enumerate(self._ui_pass_lines):
            if i < len(passes):
                rp = passes[i]
                n_inputs = len(rp.inputs)
                widget.text = (
                    f"  [{rp.pass_type}] {rp.name}"
                    f"  —  {n_inputs} input{'s' if n_inputs != 1 else ''}"
                )
            else:
                widget.text = ""

        self._ui_warning.text = ""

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
        elif event.key == spy.KeyCode.right:
            new_idx = (self.current_index + 1) % len(self.shaders)
            self._shader_list.value = new_idx
            self._load_shader(new_idx)
        elif event.key == spy.KeyCode.left:
            new_idx = (self.current_index - 1) % len(self.shaders)
            self._shader_list.value = new_idx
            self._load_shader(new_idx)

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
            self.surface.configure(width=width, height=height, vsync=False)
            if self.renderer:
                self.renderer.resize(width, height)
        else:
            self.surface.unconfigure()

    # ------------------------------------------------------------------
    # Render loop
    # ------------------------------------------------------------------

    def _uniforms(self) -> dict:
        w = self.renderer.width if self.renderer else self.window.width
        h = self.renderer.height if self.renderer else self.window.height
        mx = self.mouse_pos.x if self.mouse_down else self.mouse_click_pos.x
        my = self.mouse_pos.y if self.mouse_down else self.mouse_click_pos.y
        cx = self.mouse_click_pos.x if self.mouse_down else -abs(self.mouse_click_pos.x)
        cy = self.mouse_click_pos.y if self.mouse_down else -abs(self.mouse_click_pos.y)
        return {
            "iTime": self.time,
            "iFrame": self.frame_count,
            "iResolution": spy.float3(float(w), float(h), 1.0),
            "iMouse": spy.float4(float(mx), float(my), float(cx), float(cy)),
        }

    def run(self) -> None:
        print("Controls: ESC=exit  SPACE=pause  R=reset  LEFT/RIGHT=prev/next shader")

        timer = spy.Timer()
        fps_avg = 0.0

        while not self.window.should_close():
            self.window.process_events()

            # Check if the list selection changed
            selected = self._shader_list.value
            if selected != self.current_index:
                self._load_shader(selected)

            elapsed = timer.elapsed_s()
            timer.reset()
            if not self.paused:
                self.time += elapsed
            fps_avg = 0.95 * fps_avg + 0.05 * (1.0 / elapsed if elapsed > 0 else 0.0)

            if self.frame_count % 10 == 0:
                self._ui_time.text = f"iTime: {self.time:.3f} s"
            if self.frame_count % 30 == 0:
                self._ui_fps.text = f"FPS: {fps_avg:.1f}"

            if not self.surface.config:
                continue
            surface_texture = self.surface.acquire_next_image()
            if not surface_texture:
                continue

            self.ui.begin_frame(surface_texture.width, surface_texture.height)

            command_encoder = self.device.create_command_encoder()

            if self.renderer is not None:
                self.renderer.render(self._uniforms())
                command_encoder.blit(surface_texture, self.renderer.render_texture)

            self.ui.end_frame(surface_texture, command_encoder)
            self.device.submit_command_buffer(command_encoder.finish())
            del surface_texture
            self.surface.present()

            self.frame_count += 1

    def cleanup(self) -> None:
        if self.renderer:
            self.renderer.cleanup()


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Browse and display Slangtoy shaders interactively."
    )
    parser.add_argument(
        "--slangtoys",
        type=Path,
        default=Path("slangtoys"),
        help="Path to slangtoys directory (default: slangtoys/).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Window width. When provided, saves to config for future runs.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Window height. When provided, saves to config for future runs.",
    )
    args = parser.parse_args()

    cfg = _load_window_cfg()
    explicit_size = args.width is not None or args.height is not None
    width = args.width if args.width is not None else cfg["width"]
    height = args.height if args.height is not None else cfg["height"]

    if explicit_size:
        _save_window_cfg(width, height)
        print(f"Window config saved: {width}x{height} -> {_CFG_PATH}")
    else:
        print(f"Window config loaded: {width}x{height} from {_CFG_PATH}")

    app = SlangtoyBrowserApp(
        slangtoys_dir=args.slangtoys,
        width=width,
        height=height,
    )
    try:
        app.run()
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
