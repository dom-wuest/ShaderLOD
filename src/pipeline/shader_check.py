"""Pre-flight validation: shader presence, target function, media files."""

from __future__ import annotations

from pathlib import Path

from common.Logger import LogCategory
from shader_cfg.ShaderConfig import InputConfig, ShaderConfig

from .errors import PipelineError
from .runtime import log

# Input channel types whose `src` is *not* a local file path.
_NON_FILE_CTYPES = frozenset({"keyboard", "buffer", "writeonly"})


def slangtoy_dir(shader_id: str) -> Path:
    """Path to ``slangtoys/<shader_id>/`` (relative to current working dir)."""
    return Path("slangtoys") / shader_id


def shader_json_path(shader_id: str) -> Path:
    return slangtoy_dir(shader_id) / "shader.json"


def _validate_input(config: ShaderConfig, inp: InputConfig) -> list[str]:
    """Return a list of failure messages for one input (empty = OK)."""
    if inp.ctype in _NON_FILE_CTYPES:
        return []

    raw_paths = inp.src if isinstance(inp.src, list) else [inp.src]
    failures: list[str] = []
    for raw in raw_paths:
        if not raw:
            continue
        resolved = config.resolve_media_path(raw)
        if isinstance(resolved, str) and resolved.startswith(("http://", "https://")):
            # Remote source — skip existence check.
            continue
        if not Path(resolved).exists():
            failures.append(
                f"  channel {inp.channel} ({inp.ctype}): missing media file '{resolved}'"
            )
    return failures


def validate_shader_assets(shader_id: str) -> tuple[ShaderConfig, Path]:
    """Verify the slangtoy directory, shader.json, and media files exist.

    Returns ``(shader_config, shader_dir)``. Raises :class:`PipelineError`
    listing every missing file.
    """
    logger = log()
    shader_dir = slangtoy_dir(shader_id)
    json_path = shader_json_path(shader_id)

    if not shader_dir.is_dir():
        raise PipelineError(f"Slangtoy directory not found: {shader_dir}")
    if not json_path.is_file():
        raise PipelineError(f"shader.json not found: {json_path}")

    config = ShaderConfig.load(json_path)
    logger.info(
        f"Loaded shader '{config.shader_id}' ('{config.shader_name}') by "
        f"'{config.username}' with {len(config.renderpasses)} renderpass(es).",
        category=LogCategory.GENERAL,
    )

    slang_path = config.get_slang_path()
    if not slang_path.is_file():
        raise PipelineError(f"Slang shader file not found: {slang_path}")

    media_failures: list[str] = []
    for rp in config.renderpasses:
        for inp in rp.inputs:
            media_failures.extend(_validate_input(config, inp))

    if media_failures:
        raise PipelineError(
            "Required media files are missing:\n" + "\n".join(media_failures)
        )

    return config, shader_dir
