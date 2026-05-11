"""GPU texture-based N-dimensional look-up table with float16 storage.

Texture layout by input dimensionality:
  1D → Texture2D  (width=res0, height=1)
  2D → Texture2D  (width=res0, height=res1)
  3D → Texture3D  (width=res0, height=res1, depth=res2)
  4D → Texture2DArray (width=res0, height=res1, layers=res2*res3)
  5D → Texture2DArray (width=res0, height=res1, layers=res2*res3*res4)

For output_dim > 4, ceil(output_dim/4) textures are allocated (one per 4-channel group).
Input and output values are normalised to [0, 1] via per-dimension shift/scale coefficients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import slangpy as spy
from slangpy.experimental.gridarg import grid

from renderer.Texture import TextureSamplerConfig

_CHANNELS = 4  # RGBA per texture
_BYTES_PER_CHANNEL = 2  # float16


@dataclass
class LUTConfig:
    """Full specification for a multi-dimensional LUT."""

    input_dim: int  # 1–5
    output_dim: int  # ≥ 1
    resolutions: list[int]  # one entry per input dim
    in_domain: list[tuple[float, float]]  # (min, max) per input dim
    out_domain: list[tuple[float, float]]  # (min, max) per output dim

    def __post_init__(self) -> None:
        assert 1 <= self.input_dim <= 5, f"input_dim must be 1–5, got {self.input_dim}"
        assert self.output_dim >= 1, "output_dim must be ≥ 1"
        assert len(self.resolutions) == self.input_dim
        assert len(self.in_domain) == self.input_dim
        assert len(self.out_domain) == self.output_dim


class LUT:
    """N-dimensional look-up table backed by GPU textures (float16 RGBA)."""

    def __init__(self, device: spy.Device, config: LUTConfig) -> None:
        self.device = device
        self.config = config
        self._compute_normalization()
        self._create_samplers()
        self._create_textures()

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    def _compute_normalization(self) -> None:
        cfg = self.config
        self.in_shift = np.array([d[0] for d in cfg.in_domain], dtype=np.float32)
        self.in_scale = np.array(
            [1.0 / (d[1] - d[0]) if d[1] != d[0] else 1.0 for d in cfg.in_domain],
            dtype=np.float32,
        )
        self.out_shift = np.array([d[0] for d in cfg.out_domain], dtype=np.float32)
        self.out_scale = np.array(
            [d[1] - d[0] if d[1] != d[0] else 1.0 for d in cfg.out_domain],
            dtype=np.float32,
        )

    def _create_samplers(self) -> None:
        nearest_cfg = TextureSamplerConfig(filter="nearest", wrap="clamp")
        linear_cfg = TextureSamplerConfig(filter="linear", wrap="clamp")
        self.sampler_nearest: spy.Sampler = nearest_cfg.to_slangpy_sampler(self.device)
        self.sampler_linear: spy.Sampler = linear_cfg.to_slangpy_sampler(self.device)

    def _create_textures(self) -> None:
        num_tex = math.ceil(self.config.output_dim / _CHANNELS)
        fmt = spy.Format.rgba16_float
        usage = spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
        self._textures: list[spy.Texture] = [
            self._alloc_texture(fmt, usage, label=f"lut_out{i}") for i in range(num_tex)
        ]

    def _alloc_texture(self, fmt, usage, label: str) -> spy.Texture:
        cfg = self.config
        res = cfg.resolutions
        if cfg.input_dim == 1:
            return self.device.create_texture(
                width=res[0],
                height=1,
                format=fmt,
                usage=usage,
                label=label,
            )
        if cfg.input_dim == 2:
            return self.device.create_texture(
                width=res[0],
                height=res[1],
                format=fmt,
                usage=usage,
                label=label,
            )
        if cfg.input_dim == 3:
            return self.device.create_texture(
                type=spy.TextureType.texture_3d,
                width=res[0],
                height=res[1],
                depth=res[2],
                format=fmt,
                usage=usage,
                label=label,
            )
        # 4D and 5D: Texture2DArray where extra dims collapse into layers
        num_layers = math.prod(res[2:])
        return self.device.create_texture(
            type=spy.TextureType.texture_2d_array,
            width=res[0],
            height=res[1],
            array_length=num_layers,
            format=fmt,
            usage=usage,
            label=label,
        )

    # ------------------------------------------------------------------ #
    # Public properties / stats
    # ------------------------------------------------------------------ #

    @property
    def textures(self) -> list[spy.Texture]:
        return self._textures

    @property
    def num_textures(self) -> int:
        return len(self._textures)

    @property
    def total_texels(self) -> int:
        return math.prod(self.config.resolutions)

    def memory_bytes(self) -> int:
        return self.total_texels * _CHANNELS * _BYTES_PER_CHANNEL * self.num_textures

    def reads_per_lookup(self, nearest: bool = False) -> int:
        """Logical texture-fetch API calls per sample.

        Hardware handles interpolation for dims 0–2; higher dims require manual
        bilinear/trilinear over 2^(input_dim-3) lookups.
        """
        if nearest:
            return 1
        return 2 ** max(0, self.config.input_dim - 3)

    def stats(self) -> dict:
        mem_mb = self.memory_bytes() / (1024 * 1024)
        cfg = self.config
        return {
            "input_dim": cfg.input_dim,
            "output_dim": cfg.output_dim,
            "resolutions": cfg.resolutions,
            "total_texels": self.total_texels,
            "num_textures": self.num_textures,
            "memory_bytes": self.memory_bytes(),
            "memory_mb": round(mem_mb, 5),
            "reads_per_lookup_nearest": self.reads_per_lookup(nearest=True),
            "reads_per_lookup_linear": self.reads_per_lookup(nearest=False),
        }

    # ------------------------------------------------------------------ #
    # Filling
    # ------------------------------------------------------------------ #

    def fill_from_shader(self, module, fill_fn_name: str, **kwargs) -> None:
        """Dispatch *fill_fn_name* once per output-texture group.

        The shader receives:
          - ``lut``: the RW texture (type matched to input_dim)
          - ``texture_group_idx``: which 4-channel output group (int)
          - any extra **kwargs as uniforms
        Dispatch grid is determined automatically from the LUT's resolution.
        """
        cfg = self.config
        res = cfg.resolutions
        for tex_idx, tex in enumerate(self._textures):
            fn = module[fill_fn_name]
            kw = dict(lut=tex, texture_group_idx=tex_idx, **kwargs)
            if cfg.input_dim == 1:
                fn(idx=grid((res[0],)), **kw)  # 1-D grid → scalar int idx
            elif cfg.input_dim == 2:
                # slangpy maps grid((a,b)) → idx.y ∈ [0,a-1], idx.x ∈ [0,b-1]
                fn(idx=grid((res[1], res[0])), **kw)
            elif cfg.input_dim == 3:
                fn(idx=grid((res[2], res[1], res[0])), **kw)
            else:  # 4D / 5D: flatten extra dims into texture layers
                num_layers = math.prod(res[2:])
                fn(idx=grid((num_layers, res[1], res[0])), **kw)

    def fill_from_numpy(self, module, data: np.ndarray) -> None:
        """Upload pre-normalised [0, 1] data from CPU via a GPU copy shader.

        Args:
            module: loaded slangpy module containing the ``fill_from_buffer_*``
                    helper functions from lut_fill.slang.
            data:   numpy array with shape ``(*resolutions, output_dim)`` and
                    values already normalised to [0, 1].
        """
        cfg = self.config
        res = cfg.resolutions
        expected = tuple(res) + (cfg.output_dim,)
        if data.shape != expected:
            raise ValueError(f"Expected data shape {expected}, got {data.shape}")

        # Pad output channels to a multiple of 4
        n_tex = self.num_textures
        padded_ch = n_tex * _CHANNELS
        pad = [(0, 0)] * len(res) + [(0, padded_ch - cfg.output_dim)]
        data_padded = np.pad(data.astype(np.float32), pad, mode="constant")

        for tex_idx, tex in enumerate(self._textures):
            ch0 = tex_idx * _CHANNELS
            ch1 = ch0 + _CHANNELS
            chunk = data_padded[..., ch0:ch1]  # (*res, 4)
            # Flatten to (total_texels, 4) for StructuredBuffer upload
            flat = chunk.reshape(-1, 4).astype(np.float32)
            src_buf = spy.NDBuffer(
                self.device,
                module.float4.as_struct(),
                shape=(self.total_texels,),
            )
            src_buf.copy_from_numpy(flat)

            kw = dict(lut=tex, src_data=src_buf, texture_group_idx=tex_idx)
            if cfg.input_dim == 1:
                module["fill_from_buffer_1d"](idx=grid((res[0],)), **kw)
            elif cfg.input_dim == 2:
                module["fill_from_buffer_2d"](idx=grid((res[1], res[0])), **kw)
            elif cfg.input_dim == 3:
                module["fill_from_buffer_3d"](idx=grid((res[2], res[1], res[0])), **kw)
            else:
                num_layers = math.prod(res[2:])
                module["fill_from_buffer_2d_array"](
                    idx=grid((num_layers, res[1], res[0])), **kw
                )

    # ------------------------------------------------------------------ #
    # GPU sampling
    # ------------------------------------------------------------------ #

    def sample_gpu(
        self,
        module,
        query_points: np.ndarray,
        nearest: bool = False,
    ) -> np.ndarray:
        """Sample the LUT on GPU for a batch of query points.

        Args:
            module:       loaded slangpy module containing lut_sample_* functions.
            query_points: shape ``(N, input_dim)`` in original (unnormalised) domain.
            nearest:      use nearest-neighbour; default is linear.

        Returns:
            np.ndarray of shape ``(N, output_dim)`` in original domain.
        """
        cfg = self.config
        N = query_points.shape[0]
        samp = self.sampler_nearest if nearest else self.sampler_linear
        suffix = "nearest" if nearest else "linear"

        # Uniform arrays passed as float[] — slangpy maps these to arrays in Slang.
        in_shift = self.in_shift.tolist()
        in_scale = self.in_scale.tolist()

        all_outputs: list[np.ndarray] = []
        for tex_idx, tex in enumerate(self._textures):
            ch0 = tex_idx * _CHANNELS
            ch1 = min(ch0 + _CHANNELS, cfg.output_dim)
            os_ = np.zeros(_CHANNELS, dtype=np.float32)
            oc_ = np.ones(_CHANNELS, dtype=np.float32)
            os_[: ch1 - ch0] = self.out_shift[ch0:ch1]
            oc_[: ch1 - ch0] = self.out_scale[ch0:ch1]

            raw = self._sample_gpu_single(
                module=module,
                tex=tex,
                samp=samp,
                query_points=query_points,
                in_shift=in_shift,
                in_scale=in_scale,
                out_shift=os_.tolist(),
                out_scale=oc_.tolist(),
                suffix=suffix,
            )  # (N, 4)
            all_outputs.append(raw[:, : ch1 - ch0])

        return np.concatenate(all_outputs, axis=1)  # (N, output_dim)

    def _sample_gpu_single(
        self,
        *,
        module,
        tex: spy.Texture,
        samp: spy.Sampler,
        query_points: np.ndarray,
        in_shift: list,
        in_scale: list,
        out_shift: list,
        out_scale: list,
        suffix: str,
    ) -> np.ndarray:
        cfg = self.config
        N = query_points.shape[0]
        qf = query_points.astype(np.float32)
        fn = module[f"sample_lut_{cfg.input_dim}d_{suffix}"]

        # Build a correctly-typed query buffer so slangpy dispatches N threads.
        if cfg.input_dim == 1:
            q_buf = qf[:, 0]  # plain numpy (N,) float32 → N scalar threads
        elif cfg.input_dim == 2:
            q_buf = spy.NDBuffer(self.device, module.float2.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(qf)
        elif cfg.input_dim == 3:
            q_buf = spy.NDBuffer(self.device, module.float3.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(qf)
        elif cfg.input_dim == 4:
            q_buf = spy.NDBuffer(self.device, module.float4.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(qf)
        else:
            q_buf = spy.NDBuffer(self.device, module.Query5D.as_struct(), shape=(N,))
            q_buf.copy_from_numpy(qf)

        # Call the shader.  1-D uses scalar shift/scale; 5-D uses named params
        # (float5 doesn't exist in Slang so the function takes 5 separate floats).
        if cfg.input_dim == 1:
            result = fn(
                q_buf,
                tex,
                samp,
                float(in_shift[0]),
                float(in_scale[0]),
                out_shift,
                out_scale,
                _result=np.ndarray,
            )
        elif cfg.input_dim in (2, 3):
            result = fn(
                q_buf,
                tex,
                samp,
                in_shift,
                in_scale,
                out_shift,
                out_scale,
                _result=np.ndarray,
            )
        elif cfg.input_dim == 4:
            result = fn(
                q_buf,
                tex,
                samp,
                in_shift,
                in_scale,
                out_shift,
                out_scale,
                cfg.resolutions[2],
                cfg.resolutions[3],
                _result=np.ndarray,
            )
        else:  # 5D — 5 separate named float params for shift/scale
            result = fn(
                q_buf,
                tex,
                samp,
                in_shift0=float(in_shift[0]),
                in_shift1=float(in_shift[1]),
                in_shift2=float(in_shift[2]),
                in_shift3=float(in_shift[3]),
                in_shift4=float(in_shift[4]),
                in_scale0=float(in_scale[0]),
                in_scale1=float(in_scale[1]),
                in_scale2=float(in_scale[2]),
                in_scale3=float(in_scale[3]),
                in_scale4=float(in_scale[4]),
                out_shift=out_shift,
                out_scale=out_scale,
                res2=cfg.resolutions[2],
                res3=cfg.resolutions[3],
                res4=cfg.resolutions[4],
                _result=np.ndarray,
            )

        return result.reshape(-1, 4).astype(np.float32)
