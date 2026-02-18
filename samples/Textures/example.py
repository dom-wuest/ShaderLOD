import slangpy as spy

from pathlib import Path

from renderer.Windowed import WindowedApp
from renderer.Renderer import FragmentRenderer
from renderer.Texture import Texture2D, TextureSamplerConfig, TextureAttachment

from common.DeviceUtils import create_spy_device


def main():
    """Main entry point for windowed example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "texture_sample.slang"

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    # Create device
    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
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
        sample_dir.parent / "SlangpyTraining" / "nvidia-logo.png",
        sampler_config=TextureSamplerConfig(filter="linear", wrap="repeat"),
        vflip=True,
    )

    renderer.attach(TextureAttachment(channel0, 0))

    # Create windowed app and run
    app = WindowedApp(device, window, renderer, title_pattern="Texture Sample - {} FPS")
    app.run()


if __name__ == "__main__":
    main()
