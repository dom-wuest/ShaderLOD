from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import slangpy as spy

from lut.buffer import LUTBuffer

_F16_MAX = float(np.finfo(np.float16).max)

_CHANNELS = 4
_FORMAT = spy.Format.rgba16_float

SHADER_DIR = Path(__file__).parent / "shaders"


class LUTTexture:
    """Upload a LUTBuffer to read-only GPU texture(s) for hardware-interpolated inference.

    Texture topology per input_dim:
      1 → Texture2D(width=res0, height=1)                         hardware bilinear
      2 → Texture2D(width=res0, height=res1)                      hardware bilinear
      3 → Texture3D(width=res0, height=res1, depth=res2)          hardware trilinear
      4 → Texture2DArray(w=res0, h=res1, layers=res2*res3)        manual lerp dims 2-3
      5 → Texture2DArray(w=res0, h=res1, layers=res2*res3*res4)   manual lerp dims 2-4
      6 → Texture2DArray(w=res0, h=res1, layers=res2*res3*res4*res5) manual lerp dims 2-5

    For output_dim > 4: ceil(output_dim/4) textures are created, each holding
    4 packed rgba16_float channels.  ``self.textures`` returns the full list.

    All textures are created with ``shader_resource`` usage only (read-only).
    """

    def __init__(self, device: spy.Device, buf: LUTBuffer) -> None:
        cfg = buf.config
        if cfg.input_dim not in (1, 2, 3, 4, 5, 6):
            raise ValueError(f"LUTTexture supports input_dim 1-6, got {cfg.input_dim}")

        self.device = device
        self.config = cfg
        self._num_textures = math.ceil(cfg.output_dim / _CHANNELS)
        self._textures: list[spy.Texture] = self._upload_all(buf)

        self._sampler_nearest = device.create_sampler(
            min_filter=spy.TextureFilteringMode.point,
            mag_filter=spy.TextureFilteringMode.point,
            mip_filter=spy.TextureFilteringMode.point,
            address_u=spy.TextureAddressingMode.clamp_to_edge,
            address_v=spy.TextureAddressingMode.clamp_to_edge,
            address_w=spy.TextureAddressingMode.clamp_to_edge,
        )
        self._sampler_linear = device.create_sampler(
            min_filter=spy.TextureFilteringMode.linear,
            mag_filter=spy.TextureFilteringMode.linear,
            mip_filter=spy.TextureFilteringMode.linear,
            address_u=spy.TextureAddressingMode.clamp_to_edge,
            address_v=spy.TextureAddressingMode.clamp_to_edge,
            address_w=spy.TextureAddressingMode.clamp_to_edge,
        )

    # ------------------------------------------------------------------ #
    # Upload helpers
    # ------------------------------------------------------------------ #

    def _upload_all(self, buf: LUTBuffer) -> list[spy.Texture]:
        cfg = buf.config
        textures = []
        for t in range(self._num_textures):
            ch_start = t * _CHANNELS
            ch_end = min(ch_start + _CHANNELS, cfg.output_dim)
            # Slice output channels for this texture group
            group_data = buf.data[..., ch_start:ch_end]  # (*res, n_ch)
            textures.append(
                self._upload_one(group_data, cfg.input_dim, cfg.resolutions)
            )
        return textures

    def _upload_one(
        self,
        data: np.ndarray,  # (*resolutions, n_ch)  float32
        input_dim: int,
        resolutions: list[int],
    ) -> spy.Texture:
        n_ch = data.shape[-1]
        # Clamp to float16 range before conversion; NaN/inf from the fill shader
        # would otherwise silently corrupt the texture and crash the GPU driver.
        n_bad = int(np.sum(~np.isfinite(data)) + np.sum(np.abs(data) > _F16_MAX))
        if n_bad:
            warnings.warn(
                f"LUTTexture: {n_bad} value(s) outside float16 range "
                f"(nan/inf or |v| > {_F16_MAX}); clamping before upload. "
                "Check your fill shader for out-of-domain outputs.",
                RuntimeWarning,
                stacklevel=3,
            )
        safe = np.nan_to_num(data, nan=0.0, posinf=_F16_MAX, neginf=-_F16_MAX)
        safe = np.clip(safe, -_F16_MAX, _F16_MAX)
        pad_width = [(0, 0)] * len(resolutions) + [(0, _CHANNELS - n_ch)]
        padded = np.pad(safe, pad_width, mode="constant").astype(np.float16)

        if input_dim == 1:
            # Texture2D(width=res0, height=1) — layout: (1, res0, 4)
            tex_data = padded.reshape(1, resolutions[0], _CHANNELS)
            return self.device.create_texture(
                width=resolutions[0],
                height=1,
                format=_FORMAT,
                usage=spy.TextureUsage.shader_resource,
                data=tex_data,
                label="lut_1d",
            )

        if input_dim == 2:
            # Texture2D(width=res0, height=res1) — layout: (res1, res0, 4)
            tex_data = np.ascontiguousarray(np.transpose(padded, (1, 0, 2)))
            return self.device.create_texture(
                width=resolutions[0],
                height=resolutions[1],
                format=_FORMAT,
                usage=spy.TextureUsage.shader_resource,
                data=tex_data,
                label="lut_2d",
            )

        if input_dim == 3:
            # Texture3D(width=res0, height=res1, depth=res2)
            # layout expected: (depth, height, width, 4) = (res2, res1, res0, 4)
            tex_data = np.ascontiguousarray(np.transpose(padded, (2, 1, 0, 3)))
            return self.device.create_texture(
                type=spy.TextureType.texture_3d,
                width=resolutions[0],
                height=resolutions[1],
                depth=resolutions[2],
                format=_FORMAT,
                usage=spy.TextureUsage.shader_resource,
                data=tex_data,
                label="lut_3d",
            )

        # input_dim 4 or 5: Texture2DArray
        # Flatten dims 2..N into one array dimension (C-order → layer = i2*... + i3*... + ...)
        res0, res1 = resolutions[0], resolutions[1]
        n_layers = 1
        for r in resolutions[2:]:
            n_layers *= r

        # Reshape (*resolutions, 4) → (n_layers, res1, res0, 4)
        flat = padded.reshape(res0, res1, n_layers, _CHANNELS)
        tex_data = np.ascontiguousarray(
            np.transpose(flat, (2, 1, 0, 3))
        )  # (n_layers, res1, res0, 4)

        # Texture arrays cannot be populated at construction time — create empty
        # then upload each layer via upload_texture_data.
        tex = self.device.create_texture(
            type=spy.TextureType.texture_2d_array,
            width=res0,
            height=res1,
            array_length=n_layers,
            format=_FORMAT,
            usage=spy.TextureUsage.shader_resource,
            label=f"lut_{input_dim}d_array",
        )
        encoder = self.device.create_command_encoder()
        for layer_idx in range(n_layers):
            layer_data = np.ascontiguousarray(tex_data[layer_idx])  # (res1, res0, 4)
            encoder.upload_texture_data(tex, layer=layer_idx, mip=0, data=layer_data)
        self.device.submit_command_buffer(encoder.finish())
        return tex

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def textures(self) -> list[spy.Texture]:
        """All GPU textures; one per ceil(output_dim/4) group."""
        return self._textures

    @property
    def sampler_nearest(self) -> spy.Sampler:
        return self._sampler_nearest

    @property
    def sampler_linear(self) -> spy.Sampler:
        return self._sampler_linear

    # Kept for backward-compatibility (single-texture case)
    @property
    def texture(self) -> spy.Texture:
        if len(self._textures) != 1:
            raise AttributeError(
                "LUTTexture has multiple texture groups; use .textures instead"
            )
        return self._textures[0]

    # ------------------------------------------------------------------ #
    # Compute-shader sampling (for validation)
    # ------------------------------------------------------------------ #

    def sample(
        self,
        module,
        query: np.ndarray,
        linear: bool = True,
    ) -> np.ndarray:
        """Sample the LUT texture(s) at normalised coordinates.

        Args:
            module:   Loaded SlangPy module with ``sample_lut_texture_Nd`` functions.
            query:    Shape ``(N,)`` for 1-D, ``(N, d)`` for d-D, values in [0, 1].
            linear:   Use linear filtering; False = nearest.

        Returns:
            numpy array of shape ``(N, output_dim)`` in float32.
        """
        cfg = self.config
        samp = self._sampler_linear if linear else self._sampler_nearest
        query = np.asarray(query, dtype=np.float32)

        results = []
        for t, tex in enumerate(self._textures):
            raw = self._sample_one(
                module, query, samp, tex, cfg.input_dim, cfg.resolutions
            )
            raw = np.asarray(raw, dtype=np.float32).reshape(-1, _CHANNELS)
            ch_start = t * _CHANNELS
            ch_end = min(ch_start + _CHANNELS, cfg.output_dim)
            results.append(raw[:, : ch_end - ch_start])

        return np.concatenate(results, axis=1)

    def _sample_one(
        self,
        module,
        query: np.ndarray,
        samp,
        tex: spy.Texture,
        input_dim: int,
        resolutions: list[int],
    ) -> np.ndarray:
        """Dispatch a single texture sample via slangpy compute."""
        N = query.shape[0] if query.ndim > 1 else query.size

        if input_dim == 1:
            q = query.reshape(N)
            return module["sample_lut_texture_1d"](q, tex, samp, _result=np.ndarray)

        if input_dim == 2:
            q = query.reshape(N, 2)
            q_buf = spy.NDBuffer(self.device, module.float2.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(q)
            return module["sample_lut_texture_2d"](q_buf, tex, samp, _result=np.ndarray)

        if input_dim == 3:
            q = query.reshape(N, 3)
            q_buf = spy.NDBuffer(self.device, module.float3.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(q)
            return module["sample_lut_texture_3d"](q_buf, tex, samp, _result=np.ndarray)

        if input_dim == 4:
            q = query.reshape(N, 4)
            q_buf = spy.NDBuffer(self.device, module.float4.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(q)
            return module["sample_lut_texture_4d"](
                q_buf,
                tex,
                samp,
                resolutions[2],
                resolutions[3],
                _result=np.ndarray,
            )

        if input_dim == 5:
            q = query.reshape(N, 5)
            q_buf = spy.NDBuffer(self.device, module.Query5D.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(q)
            return module["sample_lut_texture_5d"](
                q_buf,
                tex,
                samp,
                resolutions[2],
                resolutions[3],
                resolutions[4],
                _result=np.ndarray,
            )

        # input_dim == 6
        q = query.reshape(N, 6)
        q_buf = spy.NDBuffer(self.device, module.Query6D.as_struct(), shape=(N,))
        q_buf.copy_from_numpy(q)
        return module["sample_lut_texture_6d"](
            q_buf,
            tex,
            samp,
            resolutions[2],
            resolutions[3],
            resolutions[4],
            resolutions[5],
            _result=np.ndarray,
        )
