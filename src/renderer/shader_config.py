"""Shader configuration loader for shader.json files."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass


@dataclass
class SamplerConfig:
    """Sampler configuration for texture/cubemap inputs."""
    filter: str  # "nearest", "linear", "mipmap"
    wrap: str    # "repeat", "clamp", "mirror"
    vflip: bool
    srgb: bool
    internal: str  # "byte", "float", etc.

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SamplerConfig":
        return cls(
            filter=data.get("filter", "linear"),
            wrap=data.get("wrap", "repeat"),
            vflip=data.get("vflip", False),
            srgb=data.get("srgb", False),
            internal=data.get("internal", "byte")
        )


@dataclass
class InputConfig:
    """Input channel configuration."""
    channel: int
    type: str  # "texture" or "cubemap"
    src: Union[str, List[str]]  # Single path for texture, 6 paths for cubemap
    sampler: SamplerConfig

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InputConfig":
        return cls(
            channel=data["channel"],
            type=data.get("type", "texture"),
            src=data["src"],
            sampler=SamplerConfig.from_dict(data.get("sampler", {}))
        )

    def get_absolute_paths(self, base_dir: Path) -> Union[Path, List[Path]]:
        """Convert relative src path(s) to absolute paths."""
        if isinstance(self.src, list):
            # Cubemap with 6 faces
            return [base_dir / src for src in self.src]
        else:
            # Single texture
            return base_dir / self.src


@dataclass
class ShaderConfig:
    """Complete shader configuration."""
    shader_id: str
    shader_name: str
    slang_file: str
    inputs: List[InputConfig]
    _base_dir: Optional[Path] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], base_dir: Optional[Path] = None) -> "ShaderConfig":
        return cls(
            shader_id=data["shaderId"],
            shader_name=data["shaderName"],
            slang_file=data["slangFile"],
            inputs=[InputConfig.from_dict(inp) for inp in data.get("inputs", [])],
            _base_dir=base_dir
        )

    @classmethod
    def load(cls, json_path: Union[str, Path]) -> "ShaderConfig":
        """Load shader configuration from a JSON file."""
        json_path = Path(json_path)
        with open(json_path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data, base_dir=json_path.parent)

    def get_slang_path(self) -> Path:
        """Get absolute path to the slang file."""
        if self._base_dir is None:
            return Path(self.slang_file)
        return self._base_dir / self.slang_file

    def get_input_by_channel(self, channel: int) -> Optional[InputConfig]:
        """Get input configuration for a specific channel."""
        for inp in self.inputs:
            if inp.channel == channel:
                return inp
        return None

    def get_absolute_input_paths(self) -> Dict[int, Union[Path, List[Path]]]:
        """Get all input paths as absolute paths, keyed by channel."""
        if self._base_dir is None:
            raise ValueError("Cannot resolve absolute paths: base_dir not set")
        
        return {
            inp.channel: inp.get_absolute_paths(self._base_dir)
            for inp in self.inputs
        }
    
    def get_shadertoy_url(self) -> str:
        """Get the URL to the shader on ShaderToy."""
        return f"https://www.shadertoy.com/view/{self.shader_id}"


def load_shader_config(json_path: Union[str, Path]) -> ShaderConfig:
    """Convenience function to load a shader configuration."""
    return ShaderConfig.load(json_path)
