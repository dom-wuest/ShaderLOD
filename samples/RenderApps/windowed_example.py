"""
Windowed rendering example.
Demonstrates loading a simple shader and rendering it in a window.
"""

from pathlib import Path

import slangpy as spy

from renderer.renderer import FragmentRenderer
from renderer.windowed import WindowedApp


def main():
    """Main entry point for windowed example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "simple_gradient.slang"
    
    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")
    
    # Create device
    device = spy.create_device(
        enable_debug_layers=False,
        include_paths=[sample_dir, sample_dir.parent],
    )
    
    # Create window
    window = spy.Window(width=1280, height=720, title="Simple Gradient - Windowed", resizable=True)
    
    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=window.width,
        height=window.height,
    )
    
    # Create windowed app and run
    app = WindowedApp(device, window, renderer, title="Simple Gradient - Windowed")
    app.run()


if __name__ == "__main__":
    main()
