"""
Headless rendering example.
Demonstrates loading a simple shader and rendering it to disk without a window.
"""

from pathlib import Path

from renderer.Renderer import FragmentRenderer
from renderer.Headless import HeadlessApp

from common.DeviceUtils import create_spy_device


def main():
    """Main entry point for headless example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "simple_gradient.slang"

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    print(f"Loading shader: {shader_path}")
    print()

    # Create device
    device = create_spy_device(
        include_paths=[
            sample_dir
        ],  # Ensure the sample directory is in the include path for loading modules
        enable_debug_layers=False,
    )

    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=512,
        height=512,
    )

    # Create headless renderer
    headless = HeadlessApp(device, renderer)
    headless.render_and_save()

    print()
    print()

    try:
        # Render and encode video
        headless.render_and_save_video(num_frames=120, fps=30)

    finally:
        headless.cleanup()


if __name__ == "__main__":
    main()
