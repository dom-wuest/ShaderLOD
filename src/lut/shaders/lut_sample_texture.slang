/**
 * LUT texture sampling kernels for compute-shader validation.
 *
 * All functions accept normalised coordinates (values in [0, 1]) and return
 * raw float4 texel values.  For multi-texture outputs (output_dim > 4) call
 * the appropriate function once per texture group and assemble in Python.
 *
 * Dispatch pattern (Python):
 *   result = module["sample_lut_texture_Nd"](coords_buf, tex, samp, ...)
 */

import slangpy;
import lut;

// Keep local so slangpy exposes it on this module's dispatch kernels.
struct Query5D { float x0; float x1; float x2; float x3; float x4; };
struct Query6D { float x0; float x1; float x2; float x3; float x4; float x5; };

// ─────────────────────────────────────────────────────────────────────────────
// 1-D  (Texture2D, width=res0, height=1)
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_1d(
    float               query,
    Texture2D<float4>   tex,
    SamplerState        samp
)
{
    return tex.SampleLevel(samp, float2(query, 0.5), 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 2-D  (Texture2D, width=res0, height=res1)
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_2d(
    float2              query,
    Texture2D<float4>   tex,
    SamplerState        samp
)
{
    return tex.SampleLevel(samp, query, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 3-D  (Texture3D, width=res0, height=res1, depth=res2)
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_3d(
    float3              query,
    Texture3D<float4>   tex,
    SamplerState        samp
)
{
    return tex.SampleLevel(samp, query, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 4-D  (Texture2DArray, width=res0, height=res1, array_size=res2*res3)
//       Dims 0-1: hardware bilinear.  Dims 2-3: manual lerp via _lut_lerp4d.
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_4d(
    float4                  query,  // (u0, u1, u2, u3) all in [0,1]
    Texture2DArray<float4>  tex,
    SamplerState            samp,
    int                     res2,
    int                     res3
)
{
    float f2 = max(query.z * (float)res2 - 0.5, 0.0);
    float f3 = max(query.w * (float)res3 - 0.5, 0.0);
    return _lut_lerp4d(tex, samp, query.xy, f2, f3, res2, res3);
}

// ─────────────────────────────────────────────────────────────────────────────
// 5-D  (Texture2DArray, width=res0, height=res1, array_size=res2*res3*res4)
//       Dims 0-1: hardware bilinear.  Dims 2-4: manual lerp via _lut_lerp5d.
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_5d(
    Query5D                 query,  // x0..x4 all in [0,1]
    Texture2DArray<float4>  tex,
    SamplerState            samp,
    int                     res2,
    int                     res3,
    int                     res4
)
{
    float f2 = max(query.x2 * (float)res2 - 0.5, 0.0);
    float f3 = max(query.x3 * (float)res3 - 0.5, 0.0);
    float f4 = max(query.x4 * (float)res4 - 0.5, 0.0);
    return _lut_lerp5d(tex, samp, float2(query.x0, query.x1), f2, f3, f4, res2, res3, res4);
}

// ─────────────────────────────────────────────────────────────────────────────
// 6-D  (Texture2DArray, width=res0, height=res1, array_size=res2*res3*res4*res5)
//       Dims 0-1: hardware bilinear.  Dims 2-5: manual lerp via _lut_lerp6d.
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_texture_6d(
    Query6D                 query,  // x0..x5 all in [0,1]
    Texture2DArray<float4>  tex,
    SamplerState            samp,
    int                     res2,
    int                     res3,
    int                     res4,
    int                     res5
)
{
    float f2 = max(query.x2 * (float)res2 - 0.5, 0.0);
    float f3 = max(query.x3 * (float)res3 - 0.5, 0.0);
    float f4 = max(query.x4 * (float)res4 - 0.5, 0.0);
    float f5 = max(query.x5 * (float)res5 - 0.5, 0.0);
    return _lut_lerp6d(tex, samp, float2(query.x0, query.x1), f2, f3, f4, f5, res2, res3, res4, res5);
}
