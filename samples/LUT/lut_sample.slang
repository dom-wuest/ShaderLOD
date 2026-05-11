/**
 * GPU sampling functions for N-dimensional LUTs (1D – 5D).
 *
 * Naming convention:   sample_lut_<N>d_<mode>
 *   N    = input dimensionality (1–5)
 *   mode = "linear" | "nearest"
 *
 * Every function:
 *   1. Normalises the query with per-dim shift/scale → UV in [0, 1]
 *   2. Samples the texture (hardware-interpolated for dims 0–2;
 *      manual bilinear/trilinear for dims 3–4)
 *   3. Denormalises the sampled value back to the original output domain
 *
 * Python dispatch pattern:
 *   query_buf = NDBuffer(device, spy.float2, shape=(N,))   # for 2D
 *   result = module["sample_lut_2d_linear"](
 *       query_buf, tex, samp, in_shift, in_scale, out_shift, out_scale,
 *       _result=np.ndarray)
 *
 * For 5-D queries use the Query5D struct defined at the bottom.
 */

import slangpy;

// ─────────────────────────────────────────────────────────────────────────────
// 1D
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_1d_linear(
    float               query,
    Texture2D<float4>   lut,
    SamplerState        samp,
    float               in_shift,
    float               in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float u = (query - in_shift) * in_scale;
    float4 v = lut.SampleLevel(samp, float2(u, 0.5), 0.0);
    return v * out_scale + out_shift;
}

float4 sample_lut_1d_nearest(
    float               query,
    Texture2D<float4>   lut,
    SamplerState        samp,
    float               in_shift,
    float               in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float u = (query - in_shift) * in_scale;
    float4 v = lut.SampleLevel(samp, float2(u, 0.5), 0.0);
    return v * out_scale + out_shift;
}

// ─────────────────────────────────────────────────────────────────────────────
// 2D
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_2d_linear(
    float2              query,
    Texture2D<float4>   lut,
    SamplerState        samp,
    float2              in_shift,
    float2              in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float2 uv = (query - in_shift) * in_scale;
    float4 v  = lut.SampleLevel(samp, uv, 0.0);
    return v * out_scale + out_shift;
}

float4 sample_lut_2d_nearest(
    float2              query,
    Texture2D<float4>   lut,
    SamplerState        samp,
    float2              in_shift,
    float2              in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float2 uv = (query - in_shift) * in_scale;
    float4 v  = lut.SampleLevel(samp, uv, 0.0);
    return v * out_scale + out_shift;
}

// ─────────────────────────────────────────────────────────────────────────────
// 3D
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_3d_linear(
    float3              query,
    Texture3D<float4>   lut,
    SamplerState        samp,
    float3              in_shift,
    float3              in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float3 uvw = (query - in_shift) * in_scale;
    float4 v   = lut.SampleLevel(samp, uvw, 0.0);
    return v * out_scale + out_shift;
}

float4 sample_lut_3d_nearest(
    float3              query,
    Texture3D<float4>   lut,
    SamplerState        samp,
    float3              in_shift,
    float3              in_scale,
    float4              out_shift,
    float4              out_scale
)
{
    float3 uvw = (query - in_shift) * in_scale;
    float4 v   = lut.SampleLevel(samp, uvw, 0.0);
    return v * out_scale + out_shift;
}

// ─────────────────────────────────────────────────────────────────────────────
// 4D  (hardware bilinear for dims 0–1; manual bilinear for dims 2–3)
//
// Texture layout: Texture2DArray with layer = i2 * res3 + i3.
// For "nearest" we simply round all four normalised coords to the nearest
// integer index before sampling.
// ─────────────────────────────────────────────────────────────────────────────

float4 sample_lut_4d_linear(
    float4                  query,
    Texture2DArray<float4>  lut,
    SamplerState            samp,
    float4                  in_shift,
    float4                  in_scale,
    float4                  out_shift,
    float4                  out_scale,
    int                     res2,
    int                     res3
)
{
    float4 uv4 = (query - in_shift) * in_scale;
    float u0 = uv4.x, u1 = uv4.y, u2 = uv4.z, u3 = uv4.w;

    // Continuous layer indices for dims 2 and 3
    // Centre-of-texel convention: index 0 ↔ UV 0.5/N, index N-1 ↔ UV (N-0.5)/N
    float f2 = u2 * float(res2) - 0.5;
    float f3 = u3 * float(res3) - 0.5;

    int lo2 = clamp(int(floor(f2)), 0, res2 - 1);
    int hi2 = clamp(lo2 + 1,        0, res2 - 1);
    int lo3 = clamp(int(floor(f3)), 0, res3 - 1);
    int hi3 = clamp(lo3 + 1,        0, res3 - 1);

    float t2 = f2 - floor(f2);
    float t3 = f3 - floor(f3);

    float4 v00 = lut.SampleLevel(samp, float3(u0, u1, float(lo2 * res3 + lo3)), 0.0);
    float4 v01 = lut.SampleLevel(samp, float3(u0, u1, float(lo2 * res3 + hi3)), 0.0);
    float4 v10 = lut.SampleLevel(samp, float3(u0, u1, float(hi2 * res3 + lo3)), 0.0);
    float4 v11 = lut.SampleLevel(samp, float3(u0, u1, float(hi2 * res3 + hi3)), 0.0);

    float4 v = lerp(lerp(v00, v01, t3), lerp(v10, v11, t3), t2);
    return v * out_scale + out_shift;
}

float4 sample_lut_4d_nearest(
    float4                  query,
    Texture2DArray<float4>  lut,
    SamplerState            samp,
    float4                  in_shift,
    float4                  in_scale,
    float4                  out_shift,
    float4                  out_scale,
    int                     res2,
    int                     res3
)
{
    float4 uv4 = (query - in_shift) * in_scale;
    float u0 = uv4.x, u1 = uv4.y;

    int i2 = clamp(int(uv4.z * float(res2)), 0, res2 - 1);
    int i3 = clamp(int(uv4.w * float(res3)), 0, res3 - 1);

    float4 v = lut.SampleLevel(samp, float3(u0, u1, float(i2 * res3 + i3)), 0.0);
    return v * out_scale + out_shift;
}

// ─────────────────────────────────────────────────────────────────────────────
// 5D  (hardware bilinear for dims 0–1; manual trilinear for dims 2–4)
//
// Texture layout: Texture2DArray with layer = i2*res3*res4 + i3*res4 + i4.
// 8 lookups + trilinear blend for dims 2–4.
// ─────────────────────────────────────────────────────────────────────────────

struct Query5D { float x0; float x1; float x2; float x3; float x4; };

float4 sample_lut_5d_linear(
    Query5D                 query,
    Texture2DArray<float4>  lut,
    SamplerState            samp,
    float                   in_shift0, float in_shift1, float in_shift2,
    float                   in_shift3, float in_shift4,
    float                   in_scale0, float in_scale1, float in_scale2,
    float                   in_scale3, float in_scale4,
    float4                  out_shift,
    float4                  out_scale,
    int                     res2,
    int                     res3,
    int                     res4
)
{
    float u0 = (query.x0 - in_shift0) * in_scale0;
    float u1 = (query.x1 - in_shift1) * in_scale1;
    float u2 = (query.x2 - in_shift2) * in_scale2;
    float u3 = (query.x3 - in_shift3) * in_scale3;
    float u4 = (query.x4 - in_shift4) * in_scale4;

    float f2 = u2 * float(res2) - 0.5;
    float f3 = u3 * float(res3) - 0.5;
    float f4 = u4 * float(res4) - 0.5;

    int lo2 = clamp(int(floor(f2)), 0, res2 - 1); int hi2 = clamp(lo2 + 1, 0, res2 - 1);
    int lo3 = clamp(int(floor(f3)), 0, res3 - 1); int hi3 = clamp(lo3 + 1, 0, res3 - 1);
    int lo4 = clamp(int(floor(f4)), 0, res4 - 1); int hi4 = clamp(lo4 + 1, 0, res4 - 1);

    float t2 = f2 - floor(f2);
    float t3 = f3 - floor(f3);
    float t4 = f4 - floor(f4);

    int s34 = res3 * res4;

    float4 v000 = lut.SampleLevel(samp, float3(u0,u1, float(lo2*s34 + lo3*res4 + lo4)), 0.0);
    float4 v001 = lut.SampleLevel(samp, float3(u0,u1, float(lo2*s34 + lo3*res4 + hi4)), 0.0);
    float4 v010 = lut.SampleLevel(samp, float3(u0,u1, float(lo2*s34 + hi3*res4 + lo4)), 0.0);
    float4 v011 = lut.SampleLevel(samp, float3(u0,u1, float(lo2*s34 + hi3*res4 + hi4)), 0.0);
    float4 v100 = lut.SampleLevel(samp, float3(u0,u1, float(hi2*s34 + lo3*res4 + lo4)), 0.0);
    float4 v101 = lut.SampleLevel(samp, float3(u0,u1, float(hi2*s34 + lo3*res4 + hi4)), 0.0);
    float4 v110 = lut.SampleLevel(samp, float3(u0,u1, float(hi2*s34 + hi3*res4 + lo4)), 0.0);
    float4 v111 = lut.SampleLevel(samp, float3(u0,u1, float(hi2*s34 + hi3*res4 + hi4)), 0.0);

    float4 v = lerp(
        lerp(lerp(v000, v001, t4), lerp(v010, v011, t4), t3),
        lerp(lerp(v100, v101, t4), lerp(v110, v111, t4), t3),
        t2
    );
    return v * out_scale + out_shift;
}

float4 sample_lut_5d_nearest(
    Query5D                 query,
    Texture2DArray<float4>  lut,
    SamplerState            samp,
    float                   in_shift0, float in_shift1, float in_shift2,
    float                   in_shift3, float in_shift4,
    float                   in_scale0, float in_scale1, float in_scale2,
    float                   in_scale3, float in_scale4,
    float4                  out_shift,
    float4                  out_scale,
    int                     res2,
    int                     res3,
    int                     res4
)
{
    float u0 = (query.x0 - in_shift0) * in_scale0;
    float u1 = (query.x1 - in_shift1) * in_scale1;
    float u2 = (query.x2 - in_shift2) * in_scale2;
    float u3 = (query.x3 - in_shift3) * in_scale3;
    float u4 = (query.x4 - in_shift4) * in_scale4;

    int i2 = clamp(int(u2 * float(res2)), 0, res2 - 1);
    int i3 = clamp(int(u3 * float(res3)), 0, res3 - 1);
    int i4 = clamp(int(u4 * float(res4)), 0, res4 - 1);

    int layer = i2 * res3 * res4 + i3 * res4 + i4;
    float4 v = lut.SampleLevel(samp, float3(u0, u1, float(layer)), 0.0);
    return v * out_scale + out_shift;
}
