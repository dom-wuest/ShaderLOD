// Procedural test pattern for FLIP demo / test.
// Produces a smooth gradient with three colored circles. A noise_strength uniform
// adds deterministic per-pixel noise so we can render a "noisy test" variant
// that differs from the clean reference in a controlled way.

struct PC {
    float2 iResolution;
    float noise_strength;
    int   noise_seed;
};
ConstantBuffer<PC> pc;

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 position : POSITION) {
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv = position * 0.5 + 0.5;
    return output;
}

// Simple integer hash -> [0,1).
float hash12(uint2 p, uint seed) {
    uint h = p.x * 374761393u + p.y * 668265263u + seed * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return float(h & 0x00FFFFFFu) / float(0x01000000u);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 uv = input.uv;
    float2 fragCoord = uv * pc.iResolution;

    // Smooth gradient base.
    float3 col = float3(uv.x, uv.y, 0.5 - 0.5 * uv.x);

    // Three colored circles to give the metric something with edges to detect.
    float2 c1 = pc.iResolution * float2(0.3, 0.5);
    float2 c2 = pc.iResolution * float2(0.55, 0.4);
    float2 c3 = pc.iResolution * float2(0.7, 0.65);
    float r  = pc.iResolution.y * 0.18;

    float d1 = length(fragCoord - c1) - r;
    float d2 = length(fragCoord - c2) - r;
    float d3 = length(fragCoord - c3) - r;

    col = lerp(col, float3(0.95, 0.20, 0.20), smoothstep(2.0, -2.0, d1));
    col = lerp(col, float3(0.20, 0.85, 0.30), smoothstep(2.0, -2.0, d2));
    col = lerp(col, float3(0.20, 0.40, 0.95), smoothstep(2.0, -2.0, d3));

    // Add deterministic noise scaled by uniform.
    if (pc.noise_strength > 0.0) {
        uint2 ip = uint2(fragCoord);
        float n_r = hash12(ip, uint(pc.noise_seed) + 0u) - 0.5;
        float n_g = hash12(ip, uint(pc.noise_seed) + 1u) - 0.5;
        float n_b = hash12(ip, uint(pc.noise_seed) + 2u) - 0.5;
        col += pc.noise_strength * float3(n_r, n_g, n_b);
    }

    col = clamp(col, 0.0, 1.0);
    return float4(col, 1.0);
}
