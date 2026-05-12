/**
 * LUT sampling utilities.
 *
 * Provides:
 *   - _lut_lerp4d  : manual bilinear lerp in dims 2-3 over a Texture2DArray
 *   - _lut_lerp5d  : manual trilinear lerp in dims 2-4 over a Texture2DArray
 *
 * These helpers are called by the lookup() method emitted into
 * lut_initializer_autogen.h for 4-D and 5-D LUTs.
 */

import slangpy;

/**
 * Sample a Texture2DArray with manual bilinear lerp across dims 2-3.
 *
 * The array is laid out as layer = i2 * res3 + i3.
 * Hardware bilinear applies to dims 0-1 (u, v); dims 2-3 are lerped manually.
 *
 * @param tex   Texture2DArray holding LUT data (one output group).
 * @param samp  Sampler with bilinear filtering and clamp-to-edge.
 * @param uv    Normalised UV for dims 0-1 (in [0,1]).
 * @param f2    Fractional index for dim 2, in [0, res2-1].
 * @param f3    Fractional index for dim 3, in [0, res3-1].
 * @param res2  Resolution of dim 2.
 * @param res3  Resolution of dim 3.
 */
float4 _lut_lerp4d(
    Texture2DArray<float4> tex,
    SamplerState           samp,
    float2                 uv,
    float                  f2,
    float                  f3,
    int                    res2,
    int                    res3
)
{
    int i2lo = (int)f2;
    int i2hi = min(i2lo + 1, res2 - 1);
    int i3lo = (int)f3;
    int i3hi = min(i3lo + 1, res3 - 1);
    float t2 = f2 - (float)i2lo;
    float t3 = f3 - (float)i3lo;

    float4 c00 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo * res3 + i3lo)), 0.0);
    float4 c01 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo * res3 + i3hi)), 0.0);
    float4 c10 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi * res3 + i3lo)), 0.0);
    float4 c11 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi * res3 + i3hi)), 0.0);

    return lerp(lerp(c00, c01, t3), lerp(c10, c11, t3), t2);
}

/**
 * Sample a Texture2DArray with manual trilinear lerp across dims 2-4.
 *
 * The array is laid out as layer = i2*(res3*res4) + i3*res4 + i4.
 * Hardware bilinear applies to dims 0-1 (u, v); dims 2-4 are lerped manually.
 *
 * @param tex   Texture2DArray holding LUT data (one output group).
 * @param samp  Sampler with bilinear filtering and clamp-to-edge.
 * @param uv    Normalised UV for dims 0-1 (in [0,1]).
 * @param f2    Fractional index for dim 2, in [0, res2-1].
 * @param f3    Fractional index for dim 3, in [0, res3-1].
 * @param f4    Fractional index for dim 4, in [0, res4-1].
 * @param res2  Resolution of dim 2.
 * @param res3  Resolution of dim 3.
 * @param res4  Resolution of dim 4.
 */
float4 _lut_lerp5d(
    Texture2DArray<float4> tex,
    SamplerState           samp,
    float2                 uv,
    float                  f2,
    float                  f3,
    float                  f4,
    int                    res2,
    int                    res3,
    int                    res4
)
{
    int i2lo = (int)f2; int i2hi = min(i2lo + 1, res2 - 1);
    int i3lo = (int)f3; int i3hi = min(i3lo + 1, res3 - 1);
    int i4lo = (int)f4; int i4hi = min(i4lo + 1, res4 - 1);
    float t2 = f2 - (float)i2lo;
    float t3 = f3 - (float)i3lo;
    float t4 = f4 - (float)i4lo;
    int stride34 = res3 * res4;

    float4 c000 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo*stride34 + i3lo*res4 + i4lo)), 0.0);
    float4 c001 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo*stride34 + i3lo*res4 + i4hi)), 0.0);
    float4 c010 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo*stride34 + i3hi*res4 + i4lo)), 0.0);
    float4 c011 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2lo*stride34 + i3hi*res4 + i4hi)), 0.0);
    float4 c100 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi*stride34 + i3lo*res4 + i4lo)), 0.0);
    float4 c101 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi*stride34 + i3lo*res4 + i4hi)), 0.0);
    float4 c110 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi*stride34 + i3hi*res4 + i4lo)), 0.0);
    float4 c111 = tex.SampleLevel(samp, float3(uv.x, uv.y, (float)(i2hi*stride34 + i3hi*res4 + i4hi)), 0.0);

    float4 c00 = lerp(c000, c001, t4);
    float4 c01 = lerp(c010, c011, t4);
    float4 c10 = lerp(c100, c101, t4);
    float4 c11 = lerp(c110, c111, t4);
    return lerp(lerp(c00, c01, t3), lerp(c10, c11, t3), t2);
}
