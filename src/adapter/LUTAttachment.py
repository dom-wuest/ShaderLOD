from __future__ import annotations

import slangpy as spy

from adapter.RenderAttachment import RenderAttachment
from lut.texture import LUTTexture


class LUTRenderAttachment(RenderAttachment):
    """Bind a LUTTexture's GPU textures and sampler to a fragment shader cursor.

    Expected shader globals (produced by lut_initializer_autogen.h):
      Texture2D/3D/2DArray<float4> lut_textures[LUT_NUM_TEXTURES];
      SamplerState                 lut_sampler;

    Usage::

        attachment = LUTRenderAttachment(lut_texture, linear=True)
        renderer.attach(attachment)

    Args:
        lut_texture:      The LUTTexture to bind.
        linear:           If True, bind the bilinear sampler; else nearest.
        textures_field:   Name of the texture array in the shader (default: "lut_textures").
        sampler_field:    Name of the sampler in the shader (default: "lut_sampler").
    """

    def __init__(
        self,
        lut_texture: LUTTexture,
        linear: bool = True,
        textures_field: str = "lut_textures",
        sampler_field: str = "lut_sampler",
    ) -> None:
        self.lut_texture = lut_texture
        self.linear = linear
        self.textures_field = textures_field
        self.sampler_field = sampler_field

    def attach(self, cursor: spy.ShaderCursor) -> None:
        if not cursor.has_field(self.textures_field):
            raise ValueError(
                f"Shader cursor has no field '{self.textures_field}'. "
                "Make sure lut_initializer_autogen.h is included in the shader."
            )
        if not cursor.has_field(self.sampler_field):
            raise ValueError(
                f"Shader cursor has no field '{self.sampler_field}'. "
                "Make sure lut_initializer_autogen.h is included in the shader."
            )

        tex_cursor = cursor[self.textures_field]
        for i, tex in enumerate(self.lut_texture.textures):
            tex_cursor[i] = tex

        samp = (
            self.lut_texture.sampler_linear
            if self.linear
            else self.lut_texture.sampler_nearest
        )
        cursor[self.sampler_field] = samp
