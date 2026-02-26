from __future__ import annotations

import slangpy as spy


_FLOAT_COMPATIBLE_FORMAT_TYPES = (
    spy.FormatType.float,
    spy.FormatType.unorm,
    spy.FormatType.unorm_srgb,
)


def validate_texture_for_float_ops(
    *, texture: spy.Texture, owner_name: str
) -> spy.FormatInfo:
    """Validate one 2D texture for float-domain compute operations."""
    if texture.type != spy.TextureType.texture_2d:
        raise ValueError(f"{owner_name} expects a 2D texture, got {texture.type!s}")

    format_info = spy.get_format_info(texture.format)
    if format_info.channel_count <= 0:
        raise ValueError(
            f"{owner_name} does not support texture format {format_info.name}: "
            f"invalid channel_count={format_info.channel_count}"
        )

    if format_info.is_depth or format_info.is_stencil or format_info.is_compressed:
        raise ValueError(
            f"{owner_name} does not support texture format {format_info.name}: "
            "depth/stencil/compressed formats are not supported"
        )

    if format_info.type not in _FLOAT_COMPATIBLE_FORMAT_TYPES:
        raise ValueError(
            f"{owner_name} does not support texture format {format_info.name}: "
            f"unsupported format type {format_info.type}"
        )

    return format_info


def validate_matching_texture_pair_for_float_ops(
    *,
    reference_texture: spy.Texture,
    inference_texture: spy.Texture,
    owner_name: str,
) -> spy.FormatInfo:
    """Validate that two textures are shape/type/format compatible for pairwise float ops."""
    if reference_texture.type != inference_texture.type:
        raise ValueError(
            f"{owner_name} texture type mismatch: "
            f"reference={reference_texture.type!s}, "
            f"inference={inference_texture.type!s}"
        )

    if (
        reference_texture.width != inference_texture.width
        or reference_texture.height != inference_texture.height
    ):
        raise ValueError(
            f"{owner_name} input shape mismatch: "
            f"reference={reference_texture.width}x{reference_texture.height}, "
            f"inference={inference_texture.width}x{inference_texture.height}"
        )

    if reference_texture.format != inference_texture.format:
        raise ValueError(
            f"{owner_name} input format mismatch: "
            f"reference={reference_texture.format}, "
            f"inference={inference_texture.format}"
        )

    return validate_texture_for_float_ops(
        texture=reference_texture, owner_name=owner_name
    )


def resolve_channel_count(
    *,
    format_channel_count: int,
    configured_channel_count: int | None,
    strict_match: bool,
    owner_name: str,
) -> int:
    """Resolve effective channel count from format and optional user override."""
    if configured_channel_count is None:
        return format_channel_count

    if configured_channel_count <= 0:
        raise ValueError(f"{owner_name} channel_count must be > 0 when provided")

    if strict_match:
        if configured_channel_count != format_channel_count:
            raise ValueError(
                f"{owner_name} channel_count must match texture format channels: "
                f"configured={configured_channel_count}, "
                f"format={format_channel_count}"
            )
        return configured_channel_count

    if configured_channel_count > format_channel_count:
        raise ValueError(
            f"{owner_name} channel_count exceeds texture format channels: "
            f"configured={configured_channel_count}, "
            f"format={format_channel_count}"
        )
    return configured_channel_count
