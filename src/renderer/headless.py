"""
Headless mode for fragment shader rendering.
Renders without a window and saves output to disk.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import imageio
from PIL import Image
import slangpy as spy

from .renderer import FragmentRenderer


class HeadlessRenderer:
    """
    Headless renderer that outputs to files without creating a window.
    Takes a device and renderer as input - does not create them.
    """

    def __init__(
        self,
        device: spy.Device,
        renderer: FragmentRenderer,
        output_dir: str = "output",
    ):
        """
        Initialize the headless renderer.

        Args:
            device: slangpy Device instance
            renderer: FragmentRenderer instance
            output_path: Path where the output image will be saved
        """
        self.device = device
        self.renderer = renderer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def render_and_save(
        self,
        uniforms: Optional[dict] = None,
        frame: int = 0,
        time: float = 0.0,
        name_pattern: str = "output_{:04d}.png",
    ):
        """
        Render the shader and save to disk.

        Args:
            uniforms: Optional custom uniforms
            frame: Frame number (for animations)
            time: Time value (for animations)
        """

        output_path = self.output_dir / name_pattern.format(frame)
        # Default uniforms if not provided
        if uniforms is None:
            uniforms = {
                "iTime": time,
                "iFrame": frame,
                "iResolution": spy.float2(
                    float(self.renderer.width), float(self.renderer.height)
                ),
                "iMouse": spy.float2(0.0, 0.0),
            }

        print(f"Rendering frame {frame} at time {time:.2f}s...")

        # Render the fragment shader
        framebuffer = self.renderer.render(uniforms)

        # Convert to bitmap and save
        bitmap = framebuffer.to_bitmap()
        bitmap.convert(
            spy.Bitmap.PixelFormat.rgb,
            spy.Bitmap.ComponentType.uint8,
            srgb_gamma=True,
        ).write(str(output_path))

        print(f"Saved output to: {output_path}")

    def render_sequence(
        self,
        num_frames: int,
        fps: int = 30,
        output_pattern: str = "output_{:04d}.png",
    ):
        """
        Render a sequence of frames (for animations).

        Args:
            num_frames: Number of frames to render
            fps: Frames per second (for time calculation)
            output_pattern: Output filename pattern (must include {:04d} or similar)
        """
        print(f"Rendering sequence: {num_frames} frames at {fps} fps")

        for frame in range(num_frames):
            time = frame / fps
            output_file = self.output_dir / output_pattern.format(frame)

            uniforms = {
                "iTime": time,
                "iFrame": frame,
                "iResolution": spy.float2(
                    float(self.renderer.width), float(self.renderer.height)
                ),
                "iMouse": spy.float2(0.0, 0.0),
            }

            # Render
            framebuffer = self.renderer.render(uniforms)

            # Save
            bitmap = framebuffer.to_bitmap()
            bitmap.convert(
                spy.Bitmap.PixelFormat.rgb,
                spy.Bitmap.ComponentType.uint8,
                srgb_gamma=True,
            ).write(str(output_file))

            print(f"[{frame+1}/{num_frames}] Saved: {output_file}")

        print(f"Sequence complete! Saved {num_frames} frames.")

    def render_and_save_video(
        self,
        num_frames: int,
        fps: int = 30,
        output_name: str = "output.mp4"
    ):
        """
        Render a sequence of frames and encode them into a video file.

        Args:
            num_frames: Number of frames to render
            fps: Frames per second (for time calculation and video encoding)
            output_video: Output video file path (default: output.mp4)
            codec: Video codec (default: "libx264" for H.264 MP4, etc.)
        """
        
        output_path = self.output_dir / output_name
        print(f"Rendering video: {num_frames} frames at {fps} fps")
        print(f"Output: {output_path}")

        # Collect frames
        frames = []
        for frame in range(num_frames):
            time = frame / fps
            
            uniforms = {
                "iTime": time,
                "iFrame": frame,
                "iResolution": spy.float2(
                    float(self.renderer.width), float(self.renderer.height)
                ),
                "iMouse": spy.float2(0.0, 0.0),
            }

            # Render
            framebuffer = self.renderer.render(uniforms)
            
            frame_data = framebuffer.to_numpy()[:,:,0:3] * 255.0  # Get RGB channels and convert to [0,255]
            frame_data = np.clip(frame_data, 0, 255).astype(np.uint8)  # Ensure valid uint8 range
            frames.append(frame_data)
            
            if (frame + 1) % max(1, num_frames // 10) == 0 or frame == num_frames - 1:
                print(f"[{frame+1}/{num_frames}] Rendered")

        # Write video
        print(f"Encoding video codec...")
        try:
            
            writer = imageio.get_writer(output_path, fps=fps)

            for f in frames:
                writer.append_data(f)

            writer.close()
            
            print(f"Video complete! Saved to: {output_path}")
        except Exception as e:
            print(f"Error encoding video: {e}")

    def cleanup(self):
        """Clean up resources."""
        self.renderer.cleanup()

