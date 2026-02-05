import slangpy as spy

from pathlib import Path

from renderer.windowed import WindowedApp
from renderer.renderer import FragmentRenderer
from renderer.texture import Texture2D, TextureSamplerConfig

def main():
    """Main entry point for windowed example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "texture_sample.slang"
    
    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")
    
    # Create device
    device = spy.create_device(
        enable_debug_layers=False,
        include_paths=[sample_dir, sample_dir.parent],
    )
    
    # Create window
    window = spy.Window(width=1280, height=720, resizable=False)
    
    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=window.width,
        height=window.height,
    )

    channel0 = Texture2D(
        device,
        sample_dir.parent / "SlangpyTraining" / "kit-logo.jpg",
        sampler_config=TextureSamplerConfig(filter="linear", wrap="repeat"),
        vflip=True,
    )

    renderer.attach_texture(0, channel0.texture, channel0.sampler)
    
    # Create windowed app and run
    app = WindowedApp(device, window, renderer, title_pattern="Texture Sample - {} FPS")
    app.run()


if __name__ == "__main__":
    main()