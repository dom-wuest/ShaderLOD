/**
 * Graphics-pipeline test shader for LUTTexture integration.
 *
 * Renders a fullscreen quad where each fragment:
 *   1. Maps its UV coordinate (in [0,1]²) through a 2-D LUT.
 *   2. Writes the first 4 output channels as the fragment colour.
 *
 * The LUT bindings are provided by lut_initializer_autogen.h which must be
 * on the shader compiler's include path.  The shader assumes:
 *   LUT_INPUT_DIM  == 2
 *   LUT_OUTPUT_DIM >= 1  (only first 4 channels written)
 *
 * Python test workflow:
 *   1. Build LUTBuffer from a known function over domain [(0,1),(0,1)].
 *   2. Create LUTTexture.
 *   3. Call LUTAutoGen.generate_header(config, autogen_path).
 *   4. Load this shader with the autogen dir in include_paths.
 *   5. Create FragmentRenderer + LUTRenderAttachment.
 *   6. Render → read back → compare to CPU ground truth.
 */

import lut;
#include "lut_initializer_autogen.h"

// ─────────────────────────────────────────────────────────────────────────────
// Push constants / uniforms
// ─────────────────────────────────────────────────────────────────────────────

struct PC {
    float3 iResolution;
    float  iTime;
    int    iFrame;
    float4 iMouse;
};

ConstantBuffer<PC> pc;

// ─────────────────────────────────────────────────────────────────────────────
// Vertex shader
// ─────────────────────────────────────────────────────────────────────────────

struct VertexOutput {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 pos : POSITION)
{
    VertexOutput o;
    o.position = float4(pos, 0.0, 1.0);
    o.uv       = pos * 0.5 + 0.5;  // NDC [-1,1] → UV [0,1]
    return o;
}

// ─────────────────────────────────────────────────────────────────────────────
// Fragment shader — LUT lookup
// ─────────────────────────────────────────────────────────────────────────────

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target
{
    LUT_TYPE lut = LUT_INITIALIZER;

    // Build input array from UV (already in [0,1] — domain is [(0,1),(0,1)])
    float in_coords[LUT_INPUT_DIM];
    in_coords[0] = input.uv.x;
    in_coords[1] = input.uv.y;
    // NORM is a no-op when domain is [(0,1),(0,1)], but included for
    // correctness in case the generated header has different constants.
    NORM(in_coords);

    float out_vals[LUT_OUTPUT_DIM];
    lut.lookup(in_coords, out_vals);

    // Pack first 4 outputs into fragment colour (pad with 0/1)
    float r = out_vals[0];
    float g = LUT_OUTPUT_DIM >= 2 ? out_vals[1] : 0.0;
    float b = LUT_OUTPUT_DIM >= 3 ? out_vals[2] : 0.0;
    float a = LUT_OUTPUT_DIM >= 4 ? out_vals[3] : 1.0;
    return float4(r, g, b, a);
}
