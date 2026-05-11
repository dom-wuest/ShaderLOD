/**
 * Compute shaders for filling LUT textures with test functions, and generic
 * fill-from-buffer helpers used by LUT.fill_from_numpy().
 *
 * Each fill function is dispatched with idx=grid(...) from Python.
 * idx carries the texel coordinate: int2 for 2D/1D, int3 for 3D/4D/5D.
 * The `texture_group_idx` uniform selects which 4-channel output group is
 * being written (unused in single-output cases, reserved for out_dim > 4).
 *
 * All stored values are normalised to [0, 1].
 */

import slangpy;

// ─────────────────────────────────────────────────────────────────────────────
// 1D fill:  f(x) = x   (linear ramp, x ∈ [0, 1])
// Dispatched with a 1-D grid (grid((w,))) → scalar int idx.
// ─────────────────────────────────────────────────────────────────────────────

void fill_1d_ramp(
    int             idx,
    RWTexture2D<float4> lut,
    int             texture_group_idx
)
{
    uint w, h;
    lut.GetDimensions(w, h);
    float u = (float(idx) + 0.5) / float(w);
    lut[int2(idx, 0)] = float4(u, 0.0, 0.0, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 2D fill:  4-channel output
//   ch0: Gaussian  g(x,y) = exp(-(x² + y²) / (2σ²))
//   ch1: sin(π x) * 0.5 + 0.5
//   ch2: cos(π y) * 0.5 + 0.5
//   ch3: sin(π(x+y)) * 0.5 + 0.5
// x, y ∈ [domain_min, domain_max]; g normalised using [g_min, g_max].
// ─────────────────────────────────────────────────────────────────────────────

void fill_2d_gaussian(
    int2            idx,
    RWTexture2D<float4> lut,
    float           sigma,
    float2          domain_min,
    float2          domain_max,
    float           g_min,
    float           g_max,
    int             texture_group_idx
)
{
    uint w, h;
    lut.GetDimensions(w, h);

    float u = (float(idx.x) + 0.5) / float(w);
    float v = (float(idx.y) + 0.5) / float(h);

    float x = domain_min.x + u * (domain_max.x - domain_min.x);
    float y = domain_min.y + v * (domain_max.y - domain_min.y);

    float r2    = (x * x + y * y) / (2.0 * sigma * sigma);
    float gauss = exp(-r2);

    float4 val = float4(
        (gauss - g_min) / (g_max - g_min),
        sin(3.14159265 * x) * 0.5 + 0.5,
        cos(3.14159265 * y) * 0.5 + 0.5,
        sin(3.14159265 * (x + y)) * 0.5 + 0.5
    );
    lut[idx] = val;
}

// ─────────────────────────────────────────────────────────────────────────────
// 2D fill (non-uniform resolution demo):  f(x,y) = 0.5·x + 0.5·y  (additive ramp)
// Used to show that the two axes can have different resolutions.
// ─────────────────────────────────────────────────────────────────────────────

void fill_2d_ramp_nonuniform(
    int2            idx,
    RWTexture2D<float4> lut,
    int             texture_group_idx
)
{
    uint w, h;
    lut.GetDimensions(w, h);

    float u = (float(idx.x) + 0.5) / float(w);
    float v = (float(idx.y) + 0.5) / float(h);

    float val = 0.5 * u + 0.5 * v;
    lut[idx] = float4(val, u, v, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 3D fill:  3-channel trigonom­etric output
//   ch0: sin(π x) * 0.5 + 0.5
//   ch1: cos(π y) * 0.5 + 0.5
//   ch2: sin(π z) * 0.5 + 0.5
//   ch3: sin(π x)·cos(π y)·sin(π z) * 0.5 + 0.5  (mixed)
// ─────────────────────────────────────────────────────────────────────────────

void fill_3d_sincos(
    int3            idx,
    RWTexture3D<float4> lut,
    int             texture_group_idx
)
{
    uint w, h, d;
    lut.GetDimensions(w, h, d);

    float u = (float(idx.x) + 0.5) / float(w);
    float v = (float(idx.y) + 0.5) / float(h);
    float s = (float(idx.z) + 0.5) / float(d);

    float pi = 3.14159265;
    float sx = sin(pi * u);
    float cy = cos(pi * v);
    float sz = sin(pi * s);

    lut[idx] = float4(
        sx * 0.5 + 0.5,
        cy * 0.5 + 0.5,
        sz * 0.5 + 0.5,
        sx * cy * sz * 0.5 + 0.5
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 4D fill:  f(x0…x3) = N-dimensional isotropic Gaussian
// Texture is Texture2DArray; layer = i2·res3 + i3
// ─────────────────────────────────────────────────────────────────────────────

void fill_4d_gaussian(
    int3                idx,
    RWTexture2DArray<float4> lut,
    int                 res2,
    int                 res3,
    float               sigma,
    int                 texture_group_idx
)
{
    uint w, h, layers;
    lut.GetDimensions(w, h, layers);

    float u0 = (float(idx.x) + 0.5) / float(w);
    float u1 = (float(idx.y) + 0.5) / float(h);

    int layer = idx.z;
    int i2    = layer / res3;
    int i3    = layer % res3;
    float u2  = (float(i2) + 0.5) / float(res2);
    float u3  = (float(i3) + 0.5) / float(res3);

    // Map [0,1] → [-1, 1] for a centred Gaussian
    float x0 = u0 * 2.0 - 1.0;
    float x1 = u1 * 2.0 - 1.0;
    float x2 = u2 * 2.0 - 1.0;
    float x3 = u3 * 2.0 - 1.0;

    float r2    = (x0*x0 + x1*x1 + x2*x2 + x3*x3) / (2.0 * sigma * sigma);
    float gauss = exp(-r2);

    lut[int3(idx.x, idx.y, layer)] = float4(gauss, 0.0, 0.0, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Generic fill-from-buffer helpers (used by LUT.fill_from_numpy)
// src_data is a flat StructuredBuffer<float4>; flat index = row-major.
// ─────────────────────────────────────────────────────────────────────────────

// 1-D variant: dispatched with grid((w,)) → scalar int idx.
void fill_from_buffer_1d(
    int             idx,
    RWTexture2D<float4> lut,
    StructuredBuffer<float4> src_data,
    int             texture_group_idx
)
{
    lut[int2(idx, 0)] = src_data[idx];
}

void fill_from_buffer_2d(
    int2            idx,
    RWTexture2D<float4> lut,
    StructuredBuffer<float4> src_data,
    int             texture_group_idx
)
{
    uint w, h;
    lut.GetDimensions(w, h);
    // idx.x = dim0 (width), idx.y = dim1 (height); numpy C-order: dim0 * h + dim1
    int flat = idx.x * int(h) + idx.y;
    lut[idx] = src_data[flat];
}

void fill_from_buffer_3d(
    int3            idx,
    RWTexture3D<float4> lut,
    StructuredBuffer<float4> src_data,
    int             texture_group_idx
)
{
    uint w, h, d;
    lut.GetDimensions(w, h, d);
    // idx.x=dim0, idx.y=dim1, idx.z=dim2; numpy C-order: (dim0*h + dim1)*d + dim2
    int flat = (idx.x * int(h) + idx.y) * int(d) + idx.z;
    lut[idx] = src_data[flat];
}

void fill_from_buffer_2d_array(
    int3            idx,
    RWTexture2DArray<float4> lut,
    StructuredBuffer<float4> src_data,
    int             texture_group_idx
)
{
    uint w, h, layers;
    lut.GetDimensions(w, h, layers);
    // idx.x=dim0, idx.y=dim1, idx.z=layer; numpy C-order: (dim0*h + dim1)*layers + layer
    int flat = (idx.x * int(h) + idx.y) * int(layers) + idx.z;
    lut[int3(idx.x, idx.y, idx.z)] = src_data[flat];
}
