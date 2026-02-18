"""
Windowed rendering example.
Demonstrates loading a simple shader and rendering it in a window.
"""

from pathlib import Path

import slangpy as spy

from renderer.Renderer import FragmentRenderer
from renderer.Windowed import WindowedApp

from common.DeviceUtils import create_spy_device


def main():
    """Main entry point for windowed example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "simple_gradient.slang"

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    # Create device
    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
    )

    # Create window
    window = spy.Window(width=1280, height=720, resizable=True)

    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=window.width,
        height=window.height,
    )

    # Create windowed app and run
    app = WindowedApp(
        device, window, renderer, title_pattern="Simple Gradient - {} FPS"
    )
    app.run()


if __name__ == "__main__":
    main()
