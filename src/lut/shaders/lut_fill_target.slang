/**
 * Example LUT target functions for fill_from_target / fill_from_target_buffered.
 *
 * Vectorised functions (output_dim 1-4):
 *   Signature: floatK fn(floatN coord, ...)
 *   Dispatched via slangpy per-element vectorisation; Python uses _result=np.ndarray.
 *
 * Buffered functions (any output_dim, including > 4):
 *   Signature: void fn(int idx, StructuredBuffer<float> in_coords,
 *                       RWStructuredBuffer<float> out_data, ...)
 *   in_coords[i*input_dim + d]  = coordinate d of cell i
 *   out_data [i*output_dim + k] = output channel k of cell i
 *   Dispatched via idx=grid((N_cells,)).
 */

import slangpy;

// N-D coordinate structs — keep local so slangpy exposes them on this module directly.
struct Query5D { float x0; float x1; float x2; float x3; float x4; };
struct Query6D { float x0; float x1; float x2; float x3; float x4; float x5; };

// ─────────────────────────────────────────────────────────────────────────────
// 1-D vectorised functions
// ─────────────────────────────────────────────────────────────────────────────

// f(x) = x   domain [0, 1] → [0, 1]
float fill_ramp_1d(float x)
{
    return x;
}

// f(x) = exp(-x² / (2σ²))
float fill_gaussian_1d(float x, float sigma)
{
    return exp(-(x * x) / (2.0 * sigma * sigma));
}

// ─────────────────────────────────────────────────────────────────────────────
// 2-D vectorised functions
// ─────────────────────────────────────────────────────────────────────────────

// 3-channel sinusoidal output
float3 fill_sincos_2d(float2 xy)
{
    float pi = 3.14159265358979;
    return float3(
        sin(pi * xy.x) * 0.5 + 0.5,
        cos(pi * xy.y) * 0.5 + 0.5,
        sin(pi * (xy.x + xy.y)) * 0.5 + 0.5
    );
}

// 1-channel isotropic Gaussian  domain [-2, 2]²
float fill_gaussian_2d(float2 xy, float sigma)
{
    return exp(-(xy.x * xy.x + xy.y * xy.y) / (2.0 * sigma * sigma));
}

// ─────────────────────────────────────────────────────────────────────────────
// 3-D vectorised functions
// ─────────────────────────────────────────────────────────────────────────────

// 4-channel trig output  domain [0, 1]³
float4 fill_sincos_3d(float3 xyz)
{
    float pi = 3.14159265358979;
    float sx = sin(pi * xyz.x);
    float cy = cos(pi * xyz.y);
    float sz = sin(pi * xyz.z);
    return float4(
        sx * 0.5 + 0.5,
        cy * 0.5 + 0.5,
        sz * 0.5 + 0.5,
        sx * cy * sz * 0.5 + 0.5
    );
}

// 3-channel per-axis Gaussian
float3 fill_gaussian_3d(float3 xyz, float sigma)
{
    float s2 = 2.0 * sigma * sigma;
    return float3(
        exp(-(xyz.x * xyz.x) / s2),
        exp(-(xyz.y * xyz.y) / s2),
        exp(-(xyz.z * xyz.z) / s2)
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 5-D vectorised function
// ─────────────────────────────────────────────────────────────────────────────

// f(x0..x4) = mean(x0..x4)   domain [0, 1]⁵
float fill_ramp_5d(Query5D q)
{
    return (q.x0 + q.x1 + q.x2 + q.x3 + q.x4) / 5.0;
}

// ─────────────────────────────────────────────────────────────────────────────
// 6-D vectorised function
// ─────────────────────────────────────────────────────────────────────────────

// f(x0..x5) = mean(x0..x5)   domain [0, 1]⁶
float fill_ramp_6d(Query6D q)
{
    return (q.x0 + q.x1 + q.x2 + q.x3 + q.x4 + q.x5) / 6.0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Buffered function: 2-D input, 8-channel output (output_dim > 4 example)
// ─────────────────────────────────────────────────────────────────────────────

void fill_multi_8ch(
    int                        idx,
    StructuredBuffer<float>    in_coords,
    RWStructuredBuffer<float>  out_data
)
{
    float pi = 3.14159265358979;
    float x = in_coords[idx * 2 + 0];
    float y = in_coords[idx * 2 + 1];

    out_data[idx * 8 + 0] = sin(pi * x)       * 0.5 + 0.5;
    out_data[idx * 8 + 1] = cos(pi * x)       * 0.5 + 0.5;
    out_data[idx * 8 + 2] = sin(pi * y)       * 0.5 + 0.5;
    out_data[idx * 8 + 3] = cos(pi * y)       * 0.5 + 0.5;
    out_data[idx * 8 + 4] = sin(pi * (x + y)) * 0.5 + 0.5;
    out_data[idx * 8 + 5] = cos(pi * (x + y)) * 0.5 + 0.5;
    out_data[idx * 8 + 6] = sin(2.0 * pi * x) * 0.5 + 0.5;
    out_data[idx * 8 + 7] = sin(2.0 * pi * y) * 0.5 + 0.5;
}
