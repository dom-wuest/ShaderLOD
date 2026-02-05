"""
Utility functions to create renderers and textures from ShaderConfig.
Bridges the old configuration system with the new decoupled renderer.
"""

from pathlib import Path
from typing import Union, Sequence

import slangpy as spy

from renderer.renderer import FragmentRenderer
from renderer.texture import Texture2D, TextureCubemap, TextureSamplerConfig
from renderer.shader_config import ShaderConfig


def create_renderer_from_config(
    device: spy.Device,
    config: ShaderConfig,
    width: int = 800,
    height: int = 600,
) -> FragmentRenderer:
    """
    Create a FragmentRenderer from a ShaderConfig.
    Automatically loads and attaches all configured textures.
    
    Args:
        device: slangpy Device instance
        config: ShaderConfig with shader and texture configuration
        width: Render target width
        height: Render target height
    
    Returns:
        Configured FragmentRenderer instance
    """
    if config._base_dir is None:
        raise ValueError("ShaderConfig base directory not set")
    
    slang_path = config.get_slang_path()
    renderer = FragmentRenderer(device, slang_path, width, height)
    
    # Load and attach textures from config
    for input_config in config.inputs:
        channel = input_config.channel
        
        # Create sampler config
        sampler_config = TextureSamplerConfig(
            filter=input_config.sampler.filter,
            wrap=input_config.sampler.wrap,
            srgb=input_config.sampler.srgb,
        )
        
        if input_config.type == "texture":
            # Load 2D texture
            if isinstance(input_config.src, list):
                raise ValueError(f"Texture input expects single path, got list")
            
            texture_path = config._base_dir / input_config.src
            texture_2d = Texture2D(
                device,
                texture_path,
                sampler_config=sampler_config,
                vflip=input_config.sampler.vflip,
            )
            renderer.attach_texture(channel, texture_2d.get_texture(), texture_2d.get_sampler())
            
        elif input_config.type == "cubemap":
            # Load cubemap
            if not isinstance(input_config.src, list) or len(input_config.src) != 6:
                raise ValueError(
                    f"Cubemap requires exactly 6 face paths, "
                    f"got {len(input_config.src) if isinstance(input_config.src, list) else 1}"
                )
            
            paths = [config._base_dir / src for src in input_config.src]
            cubemap = TextureCubemap(device, paths, sampler_config=sampler_config)
            renderer.attach_texture(channel, cubemap.get_texture(), cubemap.get_sampler())
        else:
            raise ValueError(f"Unknown texture type: {input_config.type}")
    
    return renderer


def texture_2d_from_config(
    device: spy.Device,
    config: ShaderConfig,
    channel: int,
) -> Texture2D:
    """
    Load a 2D texture from ShaderConfig input configuration.
    
    Args:
        device: slangpy Device instance
        config: ShaderConfig with texture configuration
        channel: Texture channel to load
    
    Returns:
        Loaded Texture2D instance
    
    Raises:
        ValueError: If channel not found or not a 2D texture
        FileNotFoundError: If texture file doesn't exist
    """
    if config._base_dir is None:
        raise ValueError("ShaderConfig base directory not set")
    
    input_config = config.get_input_by_channel(channel)
    if input_config is None:
        raise ValueError(f"No input configuration found for channel {channel}")
    
    if input_config.type != "texture":
        raise ValueError(f"Channel {channel} is not a 2D texture, got {input_config.type}")
    
    if isinstance(input_config.src, list):
        raise ValueError(f"Channel {channel} texture expects single path, got list")
    
    sampler_config = TextureSamplerConfig(
        filter=input_config.sampler.filter,
        wrap=input_config.sampler.wrap,
        srgb=input_config.sampler.srgb,
    )
    
    texture_path = config._base_dir / input_config.src
    return Texture2D(
        device,
        texture_path,
        sampler_config=sampler_config,
        vflip=input_config.sampler.vflip,
    )


def texture_cubemap_from_config(
    device: spy.Device,
    config: ShaderConfig,
    channel: int,
) -> TextureCubemap:
    """
    Load a cubemap texture from ShaderConfig input configuration.
    
    Args:
        device: slangpy Device instance
        config: ShaderConfig with texture configuration
        channel: Texture channel to load
    
    Returns:
        Loaded TextureCubemap instance
    
    Raises:
        ValueError: If channel not found or not a cubemap
        FileNotFoundError: If any cubemap face file doesn't exist
    """
    if config._base_dir is None:
        raise ValueError("ShaderConfig base directory not set")
    
    input_config = config.get_input_by_channel(channel)
    if input_config is None:
        raise ValueError(f"No input configuration found for channel {channel}")
    
    if input_config.type != "cubemap":
        raise ValueError(f"Channel {channel} is not a cubemap, got {input_config.type}")
    
    if not isinstance(input_config.src, list) or len(input_config.src) != 6:
        raise ValueError(
            f"Cubemap requires exactly 6 face paths, "
            f"got {len(input_config.src) if isinstance(input_config.src, list) else 1}"
        )
    
    sampler_config = TextureSamplerConfig(
        filter=input_config.sampler.filter,
        wrap=input_config.sampler.wrap,
        srgb=input_config.sampler.srgb,
    )
    
    paths = [config._base_dir / src for src in input_config.src]
    return TextureCubemap(device, paths, sampler_config=sampler_config)
