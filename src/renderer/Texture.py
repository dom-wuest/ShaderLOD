"""
Texture and sampler classes for managing GPU texture resources.
Independent of shader configuration - pure texture loading/creation.
"""

from pathlib import Path
from typing import Optional, Union, Sequence
from dataclasses import dataclass

import slangpy as spy
import numpy as np

from adapter.RenderAttachment import RenderAttachment


@dataclass
class TextureSamplerConfig:
    """Configuration for texture sampling behavior."""
    filter: str = "linear"  # "nearest", "linear", "mipmap"
    wrap: str = "repeat"     # "repeat", "clamp", "mirror"
    srgb: bool = False
    
    def to_slangpy_sampler(self, device: spy.Device) -> spy.Sampler:
        """Create a slangpy Sampler from this configuration."""
        filter_mode = self._get_filter_mode(self.filter)
        wrap_mode = self._get_wrap_mode(self.wrap)
        
        return device.create_sampler(
            min_filter=filter_mode,
            mag_filter=filter_mode,
            # TODO: Add support for wrap modes and other sampler settings
        )
    
    @staticmethod
    def _get_filter_mode(filter_str: str) -> spy.TextureFilteringMode:
        """Convert filter string to slangpy filtering mode."""
        filter_map = {
            "nearest": spy.TextureFilteringMode.point,
            "linear": spy.TextureFilteringMode.linear,
            "mipmap": spy.TextureFilteringMode.linear,  # TODO: Add proper mipmap support
        }
        return filter_map.get(filter_str.lower(), spy.TextureFilteringMode.linear)
    
    @staticmethod
    def _get_wrap_mode(wrap_str: str) -> spy.TextureAddressingMode:
        """Convert wrap string to slangpy address mode."""
        wrap_map = {
            "repeat": spy.TextureAddressingMode.wrap,
            "clamp": spy.TextureAddressingMode.clamp_to_border,
            "mirror": spy.TextureAddressingMode.mirror_once,
        }
        return wrap_map.get(wrap_str.lower(), spy.TextureAddressingMode.wrap)


class Texture2D:
    """Manages a 2D texture loaded from a file."""
    
    def __init__(
        self,
        device: spy.Device,
        path: Union[str, Path],
        sampler_config: Optional[TextureSamplerConfig] = None,
        vflip: bool = False,
    ):
        """
        Load a 2D texture from file.
        
        Args:
            device: slangpy Device instance
            path: Path to texture file
            sampler_config: Texture sampling configuration
            vflip: Whether to flip texture vertically
        """
        self.device = device
        self.path = Path(path)
        self.sampler_config = sampler_config or TextureSamplerConfig()
        self.vflip = vflip
        
        if not self.path.exists():
            raise FileNotFoundError(f"Texture not found: {self.path}")
        
        # Load the texture
        self._load_texture()
    
    def _load_texture(self) -> None:
        """Load texture from file."""
        loader = spy.TextureLoader(self.device)
        
        print(f"Loading texture: {self.path}")
        bitmap = spy.Bitmap.load_from_file(str(self.path))
        
        if self.vflip:
            print("Flipping texture vertically")
            bitmap.vflip()
        
        print(bitmap)
        
        self.texture = loader.load_texture(bitmap, options={
            "load_as_srgb": self.sampler_config.srgb,
        })
        
        self.sampler = self.sampler_config.to_slangpy_sampler(self.device)
    
    def get_texture(self) -> spy.Texture:
        """Get the slangpy texture object."""
        return self.texture
    
    def get_sampler(self) -> spy.Sampler:
        """Get the slangpy sampler object."""
        return self.sampler


class TextureCubemap:
    """Manages a cubemap texture loaded from 6 face files."""
    
    def __init__(
        self,
        device: spy.Device,
        paths: Sequence[Union[str, Path]],
        sampler_config: Optional[TextureSamplerConfig] = None,
    ):
        """
        Load a cubemap from 6 face files.
        
        Args:
            device: slangpy Device instance
            paths: Sequence of 6 paths (one for each cubemap face) in order:
                   [+X, -X, +Y, -Y, +Z, -Z] or similar
            sampler_config: Texture sampling configuration
        """
        if len(paths) != 6:
            raise ValueError(f"Cubemap requires exactly 6 face paths, got {len(paths)}")
        
        self.device = device
        self.paths = [Path(p) for p in paths]
        self.sampler_config = sampler_config or TextureSamplerConfig()
        
        # Verify all files exist
        for path in self.paths:
            if not path.exists():
                raise FileNotFoundError(f"Cubemap face not found: {path}")
        
        self._load_cubemap()
    
    def _load_cubemap(self) -> None:
        """Load cubemap from 6 face files."""
        loader = spy.TextureLoader(self.device)
        
        paths_str = [str(p) for p in self.paths]
        print(f"Loading cubemap with faces: {paths_str}")
        
        # Load all faces as a texture array
        tex_arr = loader.load_texture_array(paths_str, options={
            "load_as_srgb": self.sampler_config.srgb
        })
        
        # Create the cubemap texture
        face_size = tex_arr.width
        cubemap = self.device.create_texture(
            type=spy.TextureType.texture_cube,
            format=spy.Format.rgba8_unorm,
            width=face_size,
            height=face_size,
            usage=spy.TextureUsage.shader_resource,
            label="cubemap_texture",
        )
        
        # Copy each face to the cubemap
        command_encoder = self.device.create_command_encoder()
        for i in range(6):
            command_encoder.copy_texture(
                dst=cubemap, dst_layer=i, dst_mip=0, dst_offset=[0, 0, 0],
                src=tex_arr, src_layer=i, src_mip=0, src_offset=[0, 0, 0]
            )
        self.device.submit_command_buffer(command_encoder.finish())
        self.device.wait_for_idle()
        
        self.texture = cubemap
        self.sampler = self.sampler_config.to_slangpy_sampler(self.device)
        
        print(f"Cubemap loaded successfully ({face_size}x{face_size})")
    
    def get_texture(self) -> spy.Texture:
        """Get the slangpy cubemap texture object."""
        return self.texture
    
    def get_sampler(self) -> spy.Sampler:
        """Get the slangpy sampler object."""
        return self.sampler


class TextureAttachment(RenderAttachment):
    """Example of a render attachment that manages a texture resource."""
    
    def __init__(self, texture: Texture2D | TextureCubemap, channel: int):
        self.texture = texture
        self.channel = channel

    
    def attach(self, cursor: spy.ShaderCursor):
        """Attach the texture to the shader cursor."""
        if not cursor.has_field(f"iChannel{self.channel}"):
            raise ValueError(f"Shader does not have expected texture input: iChannel{self.channel}")
        
        if not cursor.has_field(f"iChannel{self.channel}_sampler"):
            raise ValueError(f"Shader does not have expected sampler input: iChannel{self.channel}_sampler")

        cursor[f"iChannel{self.channel}"] = self.texture.get_texture()
        cursor[f"iChannel{self.channel}_sampler"] = self.texture.get_sampler()