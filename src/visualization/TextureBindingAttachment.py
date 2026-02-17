from __future__ import annotations

from typing import Optional

import slangpy as spy

from adapter.RenderAttachment import RenderAttachment


class TextureBindingAttachment(RenderAttachment):
    """Attach a raw spy.Texture (+ sampler) to arbitrary shader cursor fields."""

    def __init__(
        self,
        texture: spy.Texture,
        texture_field: str,
        sampler_field: Optional[str] = None,
        sampler: Optional[spy.Sampler] = None,
    ):
        self.texture = texture
        self.texture_field = texture_field
        self.sampler_field = sampler_field
        self.sampler = sampler

    def attach(self, cursor: spy.ShaderCursor):
        if not cursor.has_field(self.texture_field):
            raise ValueError(
                f"Shader cursor does not have texture field '{self.texture_field}'"
            )
        cursor[self.texture_field] = self.texture

        if self.sampler_field is not None:
            if self.sampler is None:
                raise ValueError(
                    f"Sampler field '{self.sampler_field}' requested but no sampler provided"
                )
            if not cursor.has_field(self.sampler_field):
                raise ValueError(
                    f"Shader cursor does not have sampler field '{self.sampler_field}'"
                )
            cursor[self.sampler_field] = self.sampler
