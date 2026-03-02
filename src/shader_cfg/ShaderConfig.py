"""Shader configuration loader with Shadertoy `shader.json` support."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


@dataclass
class SamplerConfig:
    """Sampler configuration for texture/cubemap/volume inputs."""

    filter: str = "linear"  # nearest|linear|mipmap
    wrap: str = "repeat"  # repeat|clamp|mirror
    vflip: bool = False
    srgb: bool = False
    internal: str = "byte"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SamplerConfig":
        return cls(
            filter=str(data.get("filter", "linear")),
            wrap=str(data.get("wrap", "repeat")),
            vflip=_as_bool(data.get("vflip", False), default=False),
            srgb=_as_bool(data.get("srgb", False), default=False),
            internal=str(data.get("internal", "byte")),
        )


@dataclass
class InputConfig:
    """Input channel configuration for a render pass."""

    channel: int
    ctype: str  # texture|cubemap|volume|buffer|video|keyboard|...
    src: Union[str, List[str]]
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    input_id: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InputConfig":
        # Back-compat for old config keys: `type` instead of `ctype`.
        ctype = str(data.get("ctype", data.get("type", "texture"))).strip().lower()

        # Support Shadertoy schema (`filepath`) and local schema (`src`).
        raw_src: Any = data.get("src")
        if raw_src is None:
            raw_src = data.get("filepath")
        if raw_src is None:
            raw_src = data.get("filepaths")
        if raw_src is None:
            raw_src = data.get("previewfilepath", "")

        src: Union[str, List[str]]
        if isinstance(raw_src, list):
            src = [str(p) for p in raw_src]
        elif isinstance(raw_src, str):
            src = raw_src
        else:
            src = str(raw_src) if raw_src is not None else ""
        return cls(
            channel=int(data["channel"]),
            ctype=ctype,
            src=src,
            sampler=SamplerConfig.from_dict(data.get("sampler", {})),
            input_id=int(data["id"])
            if "id" in data and str(data["id"]).isdigit()
            else None,
        )


@dataclass
class RenderPassConfig:
    """One Shadertoy render pass."""

    index: int
    pass_type: str
    name: str
    inputs: List[InputConfig]
    code: str = ""

    @classmethod
    def from_dict(cls, index: int, data: Dict[str, Any]) -> "RenderPassConfig":
        raw_inputs = data.get("inputs", [])
        inputs = [
            InputConfig.from_dict(inp) for inp in raw_inputs if isinstance(inp, dict)
        ]
        return cls(
            index=index,
            pass_type=str(data.get("type", "unknown")),
            name=str(data.get("name", f"Pass {index}")),
            inputs=inputs,
            code=str(data.get("code", "")),
        )


@dataclass
class ShaderConfig:
    """Complete shader configuration for converted Shadertoy shaders."""

    shader_id: str
    shader_name: str
    username: str = ""
    renderpasses: List[RenderPassConfig] = field(default_factory=list)
    # Back-compat with old config format.
    slang_file: Optional[str] = None
    inputs: List[InputConfig] = field(default_factory=list)
    _base_dir: Optional[Path] = None

    @classmethod
    def from_dict(
        cls, data: Dict[str, Any], base_dir: Optional[Path] = None
    ) -> "ShaderConfig":
        # Shadertoy schema
        if "renderpass" in data:
            info = data.get("info", {})
            renderpasses = [
                RenderPassConfig.from_dict(i, rp)
                for i, rp in enumerate(data.get("renderpass", []))
                if isinstance(rp, dict)
            ]
            return cls(
                shader_id=str(info.get("id", base_dir.name if base_dir else "unknown")),
                shader_name=str(info.get("name", "")),
                username=str(info.get("username", "")),
                renderpasses=renderpasses,
                _base_dir=base_dir,
            )

        # Legacy local schema
        inputs = [InputConfig.from_dict(inp) for inp in data.get("inputs", [])]
        return cls(
            shader_id=str(data.get("shaderId", "unknown")),
            shader_name=str(data.get("shaderName", "")),
            slang_file=str(data.get("slangFile", "")) or None,
            inputs=inputs,
            _base_dir=base_dir,
        )

    @classmethod
    def load(cls, json_path: Union[str, Path]) -> "ShaderConfig":
        """Load shader configuration from a JSON file."""
        json_path = Path(json_path).resolve()
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, base_dir=json_path.parent)

    @property
    def is_shadertoy_config(self) -> bool:
        return len(self.renderpasses) > 0

    def get_image_pass(self) -> Optional[RenderPassConfig]:
        """Return the image render pass (or first pass if no image pass exists)."""
        if not self.renderpasses:
            return None
        for rp in self.renderpasses:
            if rp.pass_type == "image":
                return rp
        return self.renderpasses[0]

    def get_image_pass_index(self) -> int:
        image_pass = self.get_image_pass()
        if image_pass is None:
            return 0
        return image_pass.index

    def get_inputs_for_pass(
        self, pass_index: Optional[int] = None
    ) -> List[InputConfig]:
        """Get input configuration for one pass."""
        if not self.renderpasses:
            return self.inputs
        idx = self.get_image_pass_index() if pass_index is None else pass_index
        for rp in self.renderpasses:
            if rp.index == idx:
                return rp.inputs
        return []

    def get_slang_path(self, pass_index: Optional[int] = None) -> Path:
        """Get path to the Slang file associated with the selected pass."""
        if self._base_dir is None:
            if self.slang_file is not None:
                return Path(self.slang_file)
            idx = self.get_image_pass_index() if pass_index is None else pass_index
            return Path(f"renderpass_{idx}.slang")

        if self.slang_file:
            return self._base_dir / self.slang_file

        idx = self.get_image_pass_index() if pass_index is None else pass_index
        return self._base_dir / f"renderpass_{idx}.slang"

    def get_input_by_channel(
        self, channel: int, pass_index: Optional[int] = None
    ) -> Optional[InputConfig]:
        """Get input configuration for a specific channel."""
        for inp in self.get_inputs_for_pass(pass_index):
            if inp.channel == channel:
                return inp
        return None

    def resolve_media_path(self, src: str) -> Union[Path, str]:
        """Resolve Shadertoy media source path to a local file path."""
        src_path = str(src)
        if src_path.startswith("http://") or src_path.startswith("https://"):
            return src_path

        if self._base_dir is None:
            return Path(src_path.lstrip("/")).resolve()

        # Shadertoy sources are typically `/media/<...>`.
        if src_path.startswith("/media/"):
            rel = Path(src_path.lstrip("/")).relative_to("media")
            for root in [self._base_dir, *self._base_dir.parents]:
                candidate = root / "media" / rel
                if candidate.exists():
                    return candidate.resolve()
            fallback = (
                self._base_dir.parents[1] / "media" / rel
                if len(self._base_dir.parents) > 1
                else self._base_dir / "media" / rel
            )
            return fallback.resolve()

        # Relative path fallback.
        return (self._base_dir / src_path).resolve()

    def resolve_input_paths(
        self, input_config: InputConfig
    ) -> Union[Path, str, List[Union[Path, str]]]:
        """Resolve one input to local path(s)."""
        if isinstance(input_config.src, Sequence) and not isinstance(
            input_config.src, str
        ):
            return [self.resolve_media_path(str(p)) for p in input_config.src]
        return self.resolve_media_path(str(input_config.src))

    def get_shadertoy_url(self) -> str:
        """Get the URL to the shader on Shadertoy."""
        return f"https://www.shadertoy.com/view/{self.shader_id}"


def load_shader_config(json_path: Union[str, Path]) -> ShaderConfig:
    """Convenience function to load a shader configuration."""
    return ShaderConfig.load(json_path)
