"""
Utility functions to create renderers and texture attachments from ShaderConfig.
Supports both legacy config schema and Shadertoy `shader.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import slangpy as spy

from renderer.Renderer import FragmentRenderer
from renderer.Texture import (
    Texture2D,
    Texture3D,
    TextureAttachment,
    TextureCubemap,
    TextureSamplerConfig,
)
from shader_cfg.ShaderConfig import InputConfig, ShaderConfig


def _warn(warnings: List[str], message: str) -> None:
    warnings.append(message)
    print(f"WARN: {message}")


def _sampler_cfg(input_config: InputConfig) -> TextureSamplerConfig:
    return TextureSamplerConfig(
        filter=input_config.sampler.filter,
        wrap=input_config.sampler.wrap,
        srgb=input_config.sampler.srgb,
        vflip=input_config.sampler.vflip,
    )


def _is_remote_path(path: Union[Path, str]) -> bool:
    text = str(path)
    return text.startswith("http://") or text.startswith("https://")


def _discover_cubemap_faces(single_path: Path) -> Optional[List[Path]]:
    """Resolve 6 cubemap face files from a single Shadertoy cubemap source path.

    Supported local layouts:
    - `<name>_0.ext` ... `<name>_5.ext`
    - `<name>.ext` plus `<name>_1.ext` ... `<name>_5.ext`
    - `<name>_1.ext` ... `<name>_6.ext`
    """
    parent = single_path.parent
    stem = single_path.stem
    suffix = single_path.suffix

    # Preferred numeric face convention.
    faces_0_to_5 = [parent / f"{stem}_{i}{suffix}" for i in range(6)]
    if all(p.exists() for p in faces_0_to_5):
        return faces_0_to_5

    # Shadertoy mirror layout often uses the base file as first face.
    faces_base_plus_1_to_5 = [single_path] + [
        parent / f"{stem}_{i}{suffix}" for i in range(1, 6)
    ]
    if all(p.exists() for p in faces_base_plus_1_to_5):
        return faces_base_plus_1_to_5

    # Alternate numbering.
    faces_1_to_6 = [parent / f"{stem}_{i}{suffix}" for i in range(1, 7)]
    if all(p.exists() for p in faces_1_to_6):
        return faces_1_to_6

    return None


def _attach_input(
    device: spy.Device,
    renderer: FragmentRenderer,
    config: ShaderConfig,
    input_config: InputConfig,
    warnings: List[str],
) -> None:
    ctype = input_config.ctype.lower()
    channel = input_config.channel
    sampler_config = _sampler_cfg(input_config)
    resolved = config.resolve_input_paths(input_config)

    if ctype in {"music", "musicstream", "mic"}:
        _warn(
            warnings,
            f"Skipping channel {channel} ({ctype}): audio inputs are not supported yet.",
        )
        return

    if ctype in {"keyboard", "webcam"}:
        _warn(
            warnings,
            f"Skipping channel {channel} ({ctype}): runtime-generated inputs are not supported yet.",
        )
        return

    if ctype in {"texture", "buffer", "video"}:
        if isinstance(resolved, list):
            _warn(
                warnings,
                f"Skipping channel {channel}: expected a single file path for {ctype}, got list.",
            )
            return
        if _is_remote_path(resolved):
            _warn(
                warnings,
                f"Skipping channel {channel}: remote source '{resolved}' is not downloaded locally.",
            )
            return
        resolved_path = Path(resolved)
        if not resolved_path.exists():
            _warn(warnings, f"Missing resource for channel {channel}: {resolved_path}")
            return

        tex2d = Texture2D(
            device,
            resolved_path,
            sampler_config=sampler_config,
            vflip=input_config.sampler.vflip,
        )
        renderer.attach(TextureAttachment(tex2d, channel))
        return

    if ctype in {"cubemap", "cube", "texturecube"}:
        if isinstance(resolved, list):
            local_paths = [Path(p) for p in resolved if not _is_remote_path(p)]
            missing = [p for p in local_paths if not p.exists()]
            if missing:
                _warn(
                    warnings,
                    f"Missing cubemap faces for channel {channel}: {', '.join(str(p) for p in missing)}",
                )
                return
            if len(local_paths) != len(resolved):
                _warn(
                    warnings,
                    f"Skipping cubemap channel {channel}: remote cubemap faces are not supported.",
                )
                return
            cubemap = TextureCubemap(
                device,
                local_paths,
                sampler_config=sampler_config,
                vflip=input_config.sampler.vflip,
            )
            renderer.attach(TextureAttachment(cubemap, channel))
            return

        if _is_remote_path(resolved):
            _warn(
                warnings,
                f"Skipping cubemap channel {channel}: remote source '{resolved}' is not downloaded locally.",
            )
            return

        resolved_path = Path(resolved)
        faces = _discover_cubemap_faces(resolved_path)
        if faces is None:
            _warn(
                warnings,
                "Skipping cubemap channel "
                f"{channel}: could not resolve 6 cubemap faces from '{resolved_path}'. "
                "Supported layouts are <name>_0..5.ext, <name>.ext + <name>_1..5.ext, or <name>_1..6.ext.",
            )
            return

        cubemap = TextureCubemap(
            device,
            faces,
            sampler_config=sampler_config,
            vflip=input_config.sampler.vflip,
        )
        renderer.attach(TextureAttachment(cubemap, channel))
        return

    if ctype == "volume":
        try:
            if isinstance(resolved, list):
                local_paths = [Path(p) for p in resolved if not _is_remote_path(p)]
                missing = [p for p in local_paths if not p.exists()]
                if missing:
                    _warn(
                        warnings,
                        f"Missing volume slices for channel {channel}: {', '.join(str(p) for p in missing)}",
                    )
                    return
                if len(local_paths) != len(resolved):
                    _warn(
                        warnings,
                        f"Skipping volume channel {channel}: remote volume slices are not supported.",
                    )
                    return
                volume = Texture3D(
                    device,
                    local_paths,
                    sampler_config=sampler_config,
                    vflip=input_config.sampler.vflip,
                )
            else:
                if _is_remote_path(resolved):
                    _warn(
                        warnings,
                        f"Skipping volume channel {channel}: remote source '{resolved}' is not downloaded locally.",
                    )
                    return
                resolved_path = Path(resolved)
                if not resolved_path.exists():
                    _warn(
                        warnings,
                        f"Missing resource for volume channel {channel}: {resolved_path}",
                    )
                    return
                volume = Texture3D(
                    device,
                    resolved_path,
                    sampler_config=sampler_config,
                    vflip=input_config.sampler.vflip,
                )
            renderer.attach(TextureAttachment(volume, channel))
        except Exception as exc:
            _warn(
                warnings,
                f"Failed to load volume for channel {channel} from {resolved}: {exc}",
            )
        return

    _warn(warnings, f"Skipping channel {channel}: unsupported input type '{ctype}'.")


def create_renderer_from_config(
    device: spy.Device,
    config: ShaderConfig,
    width: int = 800,
    height: int = 600,
    pass_index: Optional[int] = None,
    slang_path_override: Optional[Path] = None,
    link_options: Optional[Dict[str, Any]] = None,
) -> FragmentRenderer:
    """
    Create a FragmentRenderer from ShaderConfig and attach compatible resources.

    For Shadertoy configs, this auto-selects the `image` pass (unless `pass_index` is set)
    and loads `renderpass_<idx>.slang` from the same directory. When `slang_path_override`
    is provided, that shader file is used while input attachments still come from the
    selected pass in the config. `link_options` is forwarded verbatim to the
    renderer's `load_program` (e.g. the SPIR-V dump options from
    `common.SpirvCapture`).
    """
    if config._base_dir is None:
        raise ValueError("ShaderConfig base directory not set")

    selected_pass = config.get_image_pass_index() if pass_index is None else pass_index
    slang_path = (
        config.get_slang_path(selected_pass)
        if slang_path_override is None
        else Path(slang_path_override)
    )
    renderer = FragmentRenderer(
        device, slang_path, width, height, link_options=link_options
    )

    warnings: List[str] = []
    for input_config in config.get_inputs_for_pass(selected_pass):
        _attach_input(device, renderer, config, input_config, warnings)

    if warnings:
        print(f"Loaded shader with {len(warnings)} warning(s): {slang_path}")
    return renderer


def texture_2d_from_config(
    device: spy.Device,
    config: ShaderConfig,
    channel: int,
    pass_index: Optional[int] = None,
) -> Texture2D:
    """Load a 2D texture from ShaderConfig input configuration."""
    input_config = config.get_input_by_channel(channel, pass_index=pass_index)
    if input_config is None:
        raise ValueError(f"No input configuration found for channel {channel}")

    ctype = input_config.ctype.lower()
    if ctype not in {"texture", "buffer", "video"}:
        raise ValueError(f"Channel {channel} is not a 2D texture input, got {ctype}")

    resolved = config.resolve_input_paths(input_config)
    if isinstance(resolved, list):
        raise ValueError(f"Channel {channel} expects one file, got list")
    if _is_remote_path(resolved):
        raise ValueError(f"Channel {channel} points to remote URL: {resolved}")
    resolved_path = Path(resolved)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Texture not found: {resolved_path}")

    return Texture2D(
        device,
        resolved_path,
        sampler_config=_sampler_cfg(input_config),
        vflip=input_config.sampler.vflip,
    )


def texture_cubemap_from_config(
    device: spy.Device,
    config: ShaderConfig,
    channel: int,
    pass_index: Optional[int] = None,
) -> TextureCubemap:
    """Load a cubemap texture from ShaderConfig input configuration."""
    input_config = config.get_input_by_channel(channel, pass_index=pass_index)
    if input_config is None:
        raise ValueError(f"No input configuration found for channel {channel}")

    if input_config.ctype.lower() not in {"cubemap", "cube", "texturecube"}:
        raise ValueError(f"Channel {channel} is not a cubemap input")

    resolved = config.resolve_input_paths(input_config)
    if isinstance(resolved, list):
        if len(resolved) != 6:
            raise ValueError(
                f"Cubemap channel {channel} requires exactly 6 local face paths"
            )
        if any(_is_remote_path(p) for p in resolved):
            raise ValueError(f"Cubemap channel {channel} points to remote URL(s)")
        resolved_paths = [Path(p) for p in resolved]
        missing = [p for p in resolved_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Cubemap channel {channel} has missing faces: {', '.join(str(p) for p in missing)}"
            )
    else:
        if _is_remote_path(resolved):
            raise ValueError(
                f"Cubemap channel {channel} points to remote URL: {resolved}"
            )
        resolved_paths = _discover_cubemap_faces(Path(resolved))
        if resolved_paths is None:
            raise ValueError(
                "Cubemap channel "
                f"{channel} could not resolve 6 faces from '{resolved}'. "
                "Supported layouts are <name>_0..5.ext, <name>.ext + <name>_1..5.ext, or <name>_1..6.ext."
            )

    return TextureCubemap(
        device,
        resolved_paths,
        sampler_config=_sampler_cfg(input_config),
        vflip=input_config.sampler.vflip,
    )


def texture_volume_from_config(
    device: spy.Device,
    config: ShaderConfig,
    channel: int,
    pass_index: Optional[int] = None,
) -> Texture3D:
    """Load a 3D volume texture from ShaderConfig input configuration."""
    input_config = config.get_input_by_channel(channel, pass_index=pass_index)
    if input_config is None:
        raise ValueError(f"No input configuration found for channel {channel}")

    if input_config.ctype.lower() != "volume":
        raise ValueError(f"Channel {channel} is not a volume input")

    resolved = config.resolve_input_paths(input_config)
    if isinstance(resolved, list):
        if any(_is_remote_path(p) for p in resolved):
            raise ValueError(f"Volume channel {channel} points to remote URL(s)")
        resolved_paths = [Path(p) for p in resolved]
        missing = [p for p in resolved_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Volume channel {channel} has missing slices: {', '.join(str(p) for p in missing)}"
            )
        source: Union[Path, List[Path]] = resolved_paths
    else:
        if _is_remote_path(resolved):
            raise ValueError(f"Channel {channel} points to remote URL: {resolved}")
        resolved_path = Path(resolved)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Volume source not found: {resolved_path}")
        source = resolved_path

    return Texture3D(
        device,
        source,
        sampler_config=_sampler_cfg(input_config),
        vflip=input_config.sampler.vflip,
    )
