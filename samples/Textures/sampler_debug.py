"""
Render sampler diagnostics for wrap/filter/mipmap behavior.

Produces a set of output images in output/sampler_debug/ where each image uses
different sampler settings on the same repeated UV test pattern.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import slangpy as spy
from PIL import Image

from common import save_framebuffer_to_image
from common.DeviceUtils import create_spy_device
from renderer.Renderer import FragmentRenderer
from renderer.Texture import Texture2D, TextureAttachment, TextureSamplerConfig


def _write_checkerboard(path: Path, size: int = 128, cells: int = 16) -> None:
    """Write a high-frequency checkerboard texture for mip/wrap debugging."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cell_px = max(1, size // cells)
    yy, xx = np.indices((size, size))
    checker = ((xx // cell_px + yy // cell_px) % 2).astype(np.uint8)

    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = np.where(checker == 0, 240, 30)
    rgb[..., 1] = np.where(checker == 0, 240, 30)
    rgb[..., 2] = np.where(checker == 0, 240, 30)

    # Add colored border/cross to make orientation and mirroring obvious.
    rgb[:, 0:2, :] = [255, 0, 0]
    rgb[0:2, :, :] = [0, 255, 0]
    rgb[size // 2 - 1 : size // 2 + 1, :, :] = [0, 0, 255]
    rgb[:, size // 2 - 1 : size // 2 + 1, :] = [255, 255, 0]

    Image.fromarray(rgb, mode="RGB").save(path)


def main() -> None:
    sample_dir = Path(__file__).parent
    repo_root = sample_dir.parent.parent
    shader_path = sample_dir / "sampler_debug.slang"
    output_dir = repo_root / "output" / "sampler_debug"
    checker_path = output_dir / "checker.png"

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    _write_checkerboard(checker_path)
    bitmap_info = spy.Bitmap.load_from_file(str(checker_path))
    print(
        f"checker bitmap: format={bitmap_info.pixel_format} "
        f"channels={bitmap_info.channel_count} srgb={bitmap_info.srgb_gamma}"
    )

    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
    )

    width = 1280
    height = 720

    cases = [
        ("repeat_nearest", TextureSamplerConfig(filter="nearest", wrap="repeat")),
        ("repeat_linear", TextureSamplerConfig(filter="linear", wrap="repeat")),
        ("repeat_mipmap", TextureSamplerConfig(filter="mipmap", wrap="repeat")),
        ("clamp_linear", TextureSamplerConfig(filter="linear", wrap="clamp")),
        ("mirror_linear", TextureSamplerConfig(filter="linear", wrap="mirror")),
    ]

    print(f"Saving sampler diagnostics to: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, sampler_cfg in cases:
        renderer = FragmentRenderer(
            device=device,
            slang_path=shader_path,
            width=width,
            height=height,
        )
        texture = Texture2D(
            device=device,
            path=checker_path,
            sampler_config=sampler_cfg,
            vflip=True,
        )
        tex_obj = texture.get_texture()
        mip_count = getattr(tex_obj, "mip_count", "n/a")
        print(
            f"  case {name}: gpu_format={tex_obj.format} "
            f"size={tex_obj.width}x{tex_obj.height} mips={mip_count}"
        )
        renderer.attach(TextureAttachment(texture, 0))

        framebuffer = renderer.render(
            {
                "iTime": 0.0,
                "iFrame": 0,
                "iResolution": spy.float3(float(width), float(height), 1.0),
                "iMouse": spy.float4(0.0, 0.0, 0.0, 0.0),
            }
        )
        out_path = output_dir / f"{name}.png"
        save_framebuffer_to_image(framebuffer, out_path)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
