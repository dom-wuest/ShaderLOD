"""
Windowed mode for fragment shader rendering.
Creates a window and displays the rendered output in real-time.
"""

import slangpy as spy

from common import save_framebuffer_to_image
from .Renderer import FragmentRenderer


class WindowedApp:
    """
    Windowed application that renders fragment shaders to a window.
    Takes a device, window, and renderer as input - does not create them.
    """

    def __init__(
        self,
        device: spy.Device,
        window: spy.Window,
        renderer: FragmentRenderer,
        title_pattern: str = "SlangPy Fragment Shader - {} FPS",
    ):
        """
        Initialize the windowed application.

        Args:
            device: slangpy Device instance
            window: spy.Window instance
            renderer: FragmentRenderer instance
            title_pattern: Window title pattern with FPS placeholder
        """
        self.device = device
        self.window = window
        self.renderer = renderer
        self.title_pattern = title_pattern

        self.window.title = self.title_pattern.format("0.0")

        # Create surface for the window
        self.surface = self.device.create_surface(self.window)
        self.surface.configure(
            width=self.window.width, height=self.window.height, vsync=False
        )

        # State
        self.running = True
        self.frame_count = 0
        self.time = 0.0
        self.mouse_pos = spy.float2(0.0, 0.0)
        self.mouse_click_pos = spy.float2(0.0, 0.0)
        self.mouse_down = False

        # Setup event handlers
        self.window.on_keyboard_event = self.on_keyboard_event
        self.window.on_mouse_event = self.on_mouse_event
        self.window.on_resize = self.on_resize

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        """Handle keyboard events."""
        if event.type == spy.KeyboardEventType.key_press:
            if event.key == spy.KeyCode.escape:
                self.window.close()
            elif event.key == spy.KeyCode.s:
                # Save screenshot
                save_framebuffer_to_image(
                    self.renderer.render_texture, "screenshot.png", async_write=True
                )
                print("Screenshot saved to screenshot.png")
            elif event.key == spy.KeyCode.space:
                # Toggle pause
                self.running = not self.running

    def on_mouse_event(self, event: spy.MouseEvent):
        """Handle mouse events."""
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

    def on_resize(self, width: int, height: int):
        """Handle window resize."""
        self.device.wait()
        if width > 0 and height > 0:
            self.surface.configure(width=width, height=height, vsync=False)
            self.renderer.resize(width, height)
        else:
            self.surface.unconfigure()

    def get_uniforms(self) -> dict:
        """
        Get uniform values to pass to the shader.

        Returns:
            Dictionary of uniform values
        """
        return {
            "iTime": self.time,
            "iFrame": self.frame_count,
            "iResolution": spy.float3(
                float(self.renderer.width), float(self.renderer.height), 1.0
            ),
            "iMouse": spy.float4(
                float(self.mouse_pos.x if self.mouse_down else self.mouse_click_pos.x),
                float(self.mouse_pos.y if self.mouse_down else self.mouse_click_pos.y),
                float(
                    self.mouse_click_pos.x
                    if self.mouse_down
                    else -abs(self.mouse_click_pos.x)
                ),
                float(
                    self.mouse_click_pos.y
                    if self.mouse_down
                    else -abs(self.mouse_click_pos.y)
                ),
            ),
        }

    def run(self):
        """Run the main application loop."""
        timer = spy.Timer()
        fps_avg = 0.0

        print(f"Running shader: {self.renderer.slang_path}")
        print("Controls:")
        print("  ESC   - Exit")
        print("  S     - Save screenshot")
        print("  SPACE - Pause/Resume")

        while not self.window.should_close():
            self.window.process_events()

            elapsed = timer.elapsed_s()
            timer.reset()

            if self.running:
                self.time += elapsed

            fps_avg = 0.95 * fps_avg + 0.05 * (1.0 / elapsed if elapsed > 0 else 0.0)

            # Update window title with FPS
            if self.frame_count % 30 == 0:
                self.window.title = self.title_pattern.format(f"{fps_avg:.1f}")

            # Skip rendering if surface is not configured
            if not self.surface.config:
                continue

            surface_texture = self.surface.acquire_next_image()
            if not surface_texture:
                continue

            # Render the fragment shader
            uniforms = self.get_uniforms()
            self.renderer.render(uniforms)

            # Blit to surface
            command_encoder = self.device.create_command_encoder()
            command_encoder.blit(surface_texture, self.renderer.render_texture)
            self.device.submit_command_buffer(command_encoder.finish())

            del surface_texture
            self.surface.present()

            self.frame_count += 1

        self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        self.renderer.cleanup()
