"""
Texture and sampler classes for managing GPU texture resources.
Independent of shader configuration - pure texture loading/creation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import slangpy as spy

from adapter.RenderAttachment import RenderAttachment


def _enum_attr(enum_type: object, names: list[str], default_name: str):
    for name in names:
        if hasattr(enum_type, name):
            return getattr(enum_type, name)
    return getattr(enum_type, default_name)


@dataclass
class TextureSamplerConfig:
    """Configuration for texture sampling behavior."""

    filter: str = "linear"  # nearest, linear, mipmap
    wrap: str = "repeat"  # repeat, clamp, mirror
    srgb: bool = False
    vflip: bool = False

    @property
    def use_mipmaps(self) -> bool:
        # WARNING: this might be broken in slangpy for some reason
        return self.filter.lower() == "mipmap"
        # return False

    def to_slangpy_sampler(self, device: spy.Device) -> spy.Sampler:
        """Create a slangpy sampler from this configuration."""
        min_filter, mag_filter, mip_filter = self._get_filter_modes(self.filter)
        wrap_mode = self._get_wrap_mode(self.wrap)
        return device.create_sampler(
            min_filter=min_filter,
            mag_filter=mag_filter,
            mip_filter=mip_filter,
            address_u=wrap_mode,
            address_v=wrap_mode,
            address_w=wrap_mode,
        )

    @staticmethod
    def _get_filter_modes(filter_str: str):
        filter_name = filter_str.lower()
        point = _enum_attr(spy.TextureFilteringMode, ["point", "nearest"], "linear")
        linear = _enum_attr(spy.TextureFilteringMode, ["linear"], "linear")
        if filter_name == "nearest":
            return point, point, point
        if filter_name == "mipmap":
            return linear, linear, linear
        return linear, linear, linear

    @staticmethod
    def _get_wrap_mode(wrap_str: str):
        wrap_name = wrap_str.lower()
        wrap = _enum_attr(spy.TextureAddressingMode, ["wrap", "repeat"], "wrap")
        clamp = _enum_attr(
            spy.TextureAddressingMode,
            ["clamp_to_edge", "clamp_to_border", "clamp"],
            "wrap",
        )
        mirror = _enum_attr(
            spy.TextureAddressingMode,
            ["mirror_repeat", "mirrored_repeat", "mirror", "mirror_once"],
            "wrap",
        )
        if wrap_name == "clamp":
            return clamp
        if wrap_name == "mirror":
            return mirror
        return wrap


def _texture_loader_options(
    sampler_config: TextureSamplerConfig,
) -> spy.TextureLoader.Options:
    options = spy.TextureLoader.Options()
    options.load_as_srgb = sampler_config.srgb
    options.allocate_mips = sampler_config.use_mipmaps
    options.generate_mips = sampler_config.use_mipmaps
    return options


class Texture2D:
    """Manages a 2D texture loaded from a file."""

    def __init__(
        self,
        device: spy.Device,
        path: Union[str, Path],
        sampler_config: Optional[TextureSamplerConfig] = None,
        vflip: Optional[bool] = None,
    ):
        self.device = device
        self.path = Path(path)
        self.sampler_config = sampler_config or TextureSamplerConfig()
        self.vflip = self.sampler_config.vflip if vflip is None else vflip

        if not self.path.exists():
            raise FileNotFoundError(f"Texture not found: {self.path}")

        self._load_texture()

    def _load_texture(self) -> None:
        loader = spy.TextureLoader(self.device)
        print(f"Loading texture: {self.path}")
        bitmap = spy.Bitmap.load_from_file(self.path)
        if self.vflip:
            bitmap.vflip()
        self.texture = loader.load_texture(
            bitmap,
            options=_texture_loader_options(self.sampler_config),
        )
        self.sampler = self.sampler_config.to_slangpy_sampler(self.device)

    def get_texture(self) -> spy.Texture:
        return self.texture

    def get_sampler(self) -> spy.Sampler:
        return self.sampler


class TextureCubemap:
    """Manages a cubemap texture loaded from 6 face files."""

    def __init__(
        self,
        device: spy.Device,
        paths: Sequence[Union[str, Path]],
        sampler_config: Optional[TextureSamplerConfig] = None,
        vflip: Optional[bool] = None,
    ):
        if len(paths) != 6:
            raise ValueError(f"Cubemap requires exactly 6 face paths, got {len(paths)}")

        self.device = device
        self.paths = [Path(p) for p in paths]
        self.sampler_config = sampler_config or TextureSamplerConfig()
        self.vflip = self.sampler_config.vflip if vflip is None else vflip

        for path in self.paths:
            if not path.exists():
                raise FileNotFoundError(f"Cubemap face not found: {path}")

        self._load_cubemap()

    def _load_cubemap(self) -> None:
        loader = spy.TextureLoader(self.device)
        options = _texture_loader_options(self.sampler_config)
        bitmaps = [spy.Bitmap.load_from_file(p) for p in self.paths]
        if self.vflip:
            for bitmap in bitmaps:
                bitmap.vflip()

        try:
            textures = [
                loader.load_texture(bitmap, options=options) for bitmap in bitmaps
            ]
        except Exception as e:
            raise RuntimeError(f"Failed to load cubemap faces: {e}")

        assert len(textures) == 6
        assert all(tex.format == textures[0].format for tex in textures)
        assert all(
            tex.width == textures[0].width and tex.height == textures[0].height
            for tex in textures
        )

        face_size = textures[0].width
        cubemap = self.device.create_texture(
            type=spy.TextureType.texture_cube,
            format=textures[0].format,
            width=face_size,
            height=face_size,
            mip_count=textures[0].mip_count,
            usage=spy.TextureUsage.shader_resource,
            label="cubemap_texture",
        )

        command_encoder = self.device.create_command_encoder()
        for i in range(6):
            for mip_level in range(textures[i].mip_count):
                command_encoder.copy_texture(
                    dst=cubemap,
                    dst_layer=i,
                    dst_mip=mip_level,
                    dst_offset=[0, 0, 0],
                    src=textures[i],
                    src_layer=0,
                    src_mip=mip_level,
                    src_offset=[0, 0, 0],
                )
        self.device.submit_command_buffer(command_encoder.finish())
        self.device.wait_for_idle()

        self.texture = cubemap
        self.sampler = self.sampler_config.to_slangpy_sampler(self.device)

    def get_texture(self) -> spy.Texture:
        return self.texture

    def get_sampler(self) -> spy.Sampler:
        return self.sampler


class Texture3D:
    """Manages a 3D volume texture loaded from one file or a list of slices."""

    def __init__(
        self,
        device: spy.Device,
        source: Union[str, Path, Sequence[Union[str, Path]]],
        sampler_config: Optional[TextureSamplerConfig] = None,
        vflip: Optional[bool] = None,
    ):
        self.device = device
        self.sampler_config = sampler_config or TextureSamplerConfig()
        self.vflip = self.sampler_config.vflip if vflip is None else vflip
        self.source = source
        self._load_volume()

    def _load_volume(self) -> None:
        loader = spy.TextureLoader(self.device)
        options = _texture_loader_options(self.sampler_config)

        if isinstance(self.source, Sequence) and not isinstance(
            self.source, (str, Path)
        ):
            slice_paths = [Path(p) for p in self.source]
            for path in slice_paths:
                if not path.exists():
                    raise FileNotFoundError(f"Volume slice not found: {path}")
            bitmaps = [spy.Bitmap.load_from_file(str(p)) for p in slice_paths]
            if self.vflip:
                for bitmap in bitmaps:
                    bitmap.vflip()

            try:
                tex_arr = loader.load_texture_array(bitmaps, options=options)
            except Exception:
                tex_arr = loader.load_texture_array(
                    [str(p) for p in slice_paths], options=options
                )

            depth = len(bitmaps)
            volume = self.device.create_texture(
                type=spy.TextureType.texture_3d,
                format=tex_arr.format,
                width=tex_arr.width,
                height=tex_arr.height,
                depth=depth,
                usage=spy.TextureUsage.shader_resource,
                label="volume_texture",
            )
            command_encoder = self.device.create_command_encoder()
            for z in range(depth):
                command_encoder.copy_texture(
                    dst=volume,
                    dst_layer=0,
                    dst_mip=0,
                    dst_offset=[0, 0, z],
                    src=tex_arr,
                    src_layer=z,
                    src_mip=0,
                    src_offset=[0, 0, 0],
                )
            self.device.submit_command_buffer(command_encoder.finish())
            self.device.wait_for_idle()
            self.texture = volume
            self.sampler = self.sampler_config.to_slangpy_sampler(self.device)
            return

        source_path = Path(self.source)
        if not source_path.exists():
            raise FileNotFoundError(f"Volume source not found: {source_path}")
        bitmap = spy.Bitmap.load_from_file(str(source_path))
        if self.vflip:
            bitmap.vflip()
        self.texture = loader.load_texture(bitmap, options=options)
        self.sampler = self.sampler_config.to_slangpy_sampler(self.device)

    def get_texture(self) -> spy.Texture:
        return self.texture

    def get_sampler(self) -> spy.Sampler:
        return self.sampler


class TextureAttachment(RenderAttachment):
    """Attach a texture resource to `iChannelN` + `_iChannelN_sampler`."""

    def __init__(self, texture: Texture2D | TextureCubemap | Texture3D, channel: int):
        self.texture = texture
        self.channel = channel

    def attach(self, cursor: spy.ShaderCursor):
        if not cursor.has_field(f"iChannel{self.channel}"):
            raise ValueError(
                f"Shader does not have expected texture input: iChannel{self.channel}"
            )

        if not cursor.has_field(f"_iChannel{self.channel}_sampler"):
            raise ValueError(
                f"Shader does not have expected sampler input: _iChannel{self.channel}_sampler"
            )

        cursor[f"iChannel{self.channel}"] = self.texture.get_texture()
        cursor[f"_iChannel{self.channel}_sampler"] = self.texture.get_sampler()
