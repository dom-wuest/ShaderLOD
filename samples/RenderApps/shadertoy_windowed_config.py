"""
Windowed Shadertoy config sample.
Loads a converted `shader.json` from `slangtoys/<id>/` and renders interactively.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import slangpy as spy

from common.DeviceUtils import create_spy_device
from renderer.Windowed import WindowedApp
from shader_cfg.ShaderConfig import load_shader_config
from shader_cfg.ShaderConfigUtils import create_renderer_from_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a converted Shadertoy from slangtoys/<id>/shader.json in a window."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("slangtoys/4slGD4/shader.json"),
        help="Path to Shadertoy shader.json (default: slangtoys/4slGD4/shader.json).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Window width.")
    parser.add_argument("--height", type=int, default=720, help="Window height.")
    args = parser.parse_args()

    config_path = args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    config = load_shader_config(config_path)

    include_paths = [config_path.parent, Path(__file__).parent]
    device = create_spy_device(include_paths=include_paths, enable_debug_layers=False)

    window = spy.Window(width=args.width, height=args.height, resizable=True)
    renderer = create_renderer_from_config(
        device=device,
        config=config,
        width=window.width,
        height=window.height,
    )

    app = WindowedApp(
        device=device,
        window=window,
        renderer=renderer,
        title_pattern=f"Shadertoy {config.shader_id} - {config.shader_name} - {{}} FPS",
    )
    app.run()


if __name__ == "__main__":
    main()
