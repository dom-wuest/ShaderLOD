from __future__ import annotations

from pathlib import Path
import slangpy as spy

from renderer.Renderer import FragmentRenderer
from visualization.TextureBindingAttachment import TextureBindingAttachment

COMPARE_VIEW_SHADER_PATH = Path(__file__).parent / "shaders" / "compare_view.slang"


class CompareViewApp:
    """Windowed app that compares two renderers using a third compositing renderer."""

    MODE_NAMES = {
        0: "Split",
        1: "Reference",
        2: "MLP",
        3: "Difference",
    }

    COLORMAP_NAMES = {
        0: "Grayscale",
        1: "Magma",
        2: "Turbo",
    }

    def __init__(
        self,
        device: spy.Device,
        window: spy.Window,
        reference_renderer: FragmentRenderer,
        mlp_renderer: FragmentRenderer,
        title_pattern: str = "Compare View - {} FPS",
    ):
        self.device = device
        self.window = window
        self.reference_renderer = reference_renderer
        self.mlp_renderer = mlp_renderer
        self.title_pattern = title_pattern

        self.surface = self.device.create_surface(self.window)
        self.surface.configure(
            width=self.window.width,
            height=self.window.height,
            vsync=False,
        )

        self.running = True
        self.frame_count = 0
        self.time = 0.0
        self.mouse_pos = spy.float2(0.0, 0.0)
        self.mouse_down = False

        self.view_mode = 0
        self.colormap_mode = 1
        self.diff_scale = 8.0

        self.window.title = self.title_pattern.format("0.0")
        self.window.on_keyboard_event = self.on_keyboard_event
        self.window.on_mouse_event = self.on_mouse_event
        self.window.on_resize = self.on_resize

        sampler = device.create_sampler(
            min_filter=spy.TextureFilteringMode.linear,
            mag_filter=spy.TextureFilteringMode.linear,
        )

        self.composite_renderer = FragmentRenderer(
            device=device,
            slang_path=COMPARE_VIEW_SHADER_PATH,
            width=window.width,
            height=window.height,
        )
        self.composite_renderer.attach(
            TextureBindingAttachment(
                reference_renderer.render_texture,
                texture_field="sourceA",
                sampler_field="sourceA_sampler",
                sampler=sampler,
            )
        )
        self.composite_renderer.attach(
            TextureBindingAttachment(
                mlp_renderer.render_texture,
                texture_field="sourceB",
                sampler_field="sourceB_sampler",
                sampler=sampler,
            )
        )

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if event.type != spy.KeyboardEventType.key_press:
            return

        if event.key == spy.KeyCode.escape:
            self.window.close()
        elif event.key == spy.KeyCode.space:
            self.running = not self.running
        elif event.key == spy.KeyCode.s:
            bitmap = self.composite_renderer.render_texture.to_bitmap()
            bitmap.convert(
                spy.Bitmap.PixelFormat.rgb,
                spy.Bitmap.ComponentType.uint8,
                srgb_gamma=True,
            ).write_async("compare_screenshot.png")
            print("Screenshot saved to compare_screenshot.png")
        elif event.key == spy.KeyCode.q:
            self.view_mode = 0
        elif event.key == spy.KeyCode.w:
            self.view_mode = 1
        elif event.key == spy.KeyCode.e:
            self.view_mode = 2
        elif event.key == spy.KeyCode.r:
            self.view_mode = 3
        elif event.key == spy.KeyCode.c:
            self.colormap_mode = (self.colormap_mode + 1) % len(self.COLORMAP_NAMES)
            print(f"Colormap: {self.COLORMAP_NAMES[self.colormap_mode]}")
        elif event.key == spy.KeyCode.z:
            self.diff_scale = max(0.125, self.diff_scale * 0.5)
            print(f"Diff scale: {self.diff_scale:.3f}")
        elif event.key == spy.KeyCode.x:
            self.diff_scale = min(1024.0, self.diff_scale * 2.0)
            print(f"Diff scale: {self.diff_scale:.3f}")

    def on_mouse_event(self, event: spy.MouseEvent):
        if event.type == spy.MouseEventType.move and self.mouse_down:
            self.mouse_pos = event.pos
        elif event.type == spy.MouseEventType.button_down:
            if event.button == spy.MouseButton.left:
                self.mouse_down = True
        elif event.type == spy.MouseEventType.button_up:
            if event.button == spy.MouseButton.left:
                self.mouse_down = False

    def on_resize(self, width: int, height: int):
        self.device.wait()
        if width > 0 and height > 0:
            self.surface.configure(width=width, height=height, vsync=False)
            self.reference_renderer.resize(width, height)
            self.mlp_renderer.resize(width, height)
            self.composite_renderer.resize(width, height)
        else:
            self.surface.unconfigure()

    def _base_uniforms(self) -> dict[str, float | int | tuple[float, float]]:
        return {
            "iTime": self.time,
            "iFrame": self.frame_count,
            "iResolution": (float(self.window.width), float(self.window.height)),
            "iMouse": (float(self.mouse_pos.x), float(self.mouse_pos.y)),
        }

    def run(self):
        timer = spy.Timer()
        fps_avg = 0.0

        print("Running compare view")
        print("Controls:")
        print("  ESC     - Exit")
        print("  SPACE   - Pause/Resume")
        print("  S       - Save screenshot")
        print("  Q/W/E/R - View mode: Split / Reference / MLP / Difference")
        print("  C       - Cycle difference colormap")
        print("  Z/X     - Decrease/Increase difference magnification")

        while not self.window.should_close():
            self.window.process_events()

            elapsed = timer.elapsed_s()
            timer.reset()

            if self.running:
                self.time += elapsed

            fps_avg = 0.95 * fps_avg + 0.05 * (1.0 / elapsed if elapsed > 0 else 0.0)

            if self.frame_count % 30 == 0:
                mode = self.MODE_NAMES[self.view_mode]
                cmap = self.COLORMAP_NAMES[self.colormap_mode]
                self.window.title = self.title_pattern.format(
                    f"{fps_avg:.1f} | {mode} | cmap={cmap} | diffScale={self.diff_scale:.2f}"
                )

            if not self.surface.config:
                continue

            surface_texture = self.surface.acquire_next_image()
            if not surface_texture:
                continue

            uniforms = self._base_uniforms()
            self.reference_renderer.render(uniforms)
            self.mlp_renderer.render(uniforms)

            composite_uniforms = dict(uniforms)
            composite_uniforms.update(
                {
                    "viewMode": self.view_mode,
                    "colorMapMode": self.colormap_mode,
                    "diffScale": self.diff_scale,
                }
            )
            self.composite_renderer.render(composite_uniforms)

            command_encoder = self.device.create_command_encoder()
            command_encoder.blit(
                surface_texture, self.composite_renderer.render_texture
            )
            self.device.submit_command_buffer(command_encoder.finish())

            del surface_texture
            self.surface.present()

            self.frame_count += 1

        self.cleanup()

    def cleanup(self):
        self.reference_renderer.cleanup()
        self.mlp_renderer.cleanup()
        self.composite_renderer.cleanup()
