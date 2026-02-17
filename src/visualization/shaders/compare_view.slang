import slangpy;

Texture2D<float4> sourceA;
SamplerState sourceA_sampler;

Texture2D<float4> sourceB;
SamplerState sourceB_sampler;

struct PC {
    float2 iResolution;
    float2 iMouse;
    float iTime;
    int iFrame;

    int viewMode;      // 0=split, 1=A, 2=B, 3=diff
    int colorMapMode;  // 0=grayscale, 1=magma-like, 2=turbo-like
    float diffScale;
};
ConstantBuffer<PC> pc;

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 position: POSITION) {
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv = position * 0.5 + 0.5;
    output.uv.y = 1.0 - output.uv.y;
    return output;
}

float3 color_map_magma(float x)
{
    x = saturate(x);
    float3 c0 = float3(0.0015, 0.0005, 0.0139);
    float3 c1 = float3(0.2297, 0.0469, 0.4366);
    float3 c2 = float3(0.5500, 0.1610, 0.5057);
    float3 c3 = float3(0.8688, 0.2877, 0.4093);
    float3 c4 = float3(0.9947, 0.6244, 0.4274);
    float3 c5 = float3(0.9871, 0.9914, 0.7495);

    if (x < 0.2) return lerp(c0, c1, x / 0.2);
    if (x < 0.4) return lerp(c1, c2, (x - 0.2) / 0.2);
    if (x < 0.6) return lerp(c2, c3, (x - 0.4) / 0.2);
    if (x < 0.8) return lerp(c3, c4, (x - 0.6) / 0.2);
    return lerp(c4, c5, (x - 0.8) / 0.2);
}

float3 color_map_turbo(float x)
{
    x = saturate(x);
    float3 c0 = float3(0.18995, 0.07176, 0.23217);
    float3 c1 = float3(0.27628, 0.47630, 0.97274);
    float3 c2 = float3(0.14167, 0.80756, 0.42570);
    float3 c3 = float3(0.98360, 0.75800, 0.18700);
    float3 c4 = float3(0.59500, 0.04700, 0.03700);

    if (x < 0.25) return lerp(c0, c1, x / 0.25);
    if (x < 0.5) return lerp(c1, c2, (x - 0.25) / 0.25);
    if (x < 0.75) return lerp(c2, c3, (x - 0.5) / 0.25);
    return lerp(c3, c4, (x - 0.75) / 0.25);
}

float3 apply_color_map(float v)
{
    if (pc.colorMapMode == 1) return color_map_magma(v);
    if (pc.colorMapMode == 2) return color_map_turbo(v);
    return float3(v, v, v);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 uv = input.uv;

    float3 a = sourceA.Sample(sourceA_sampler, uv).rgb;
    float3 b = sourceB.Sample(sourceB_sampler, uv).rgb;

    if (pc.viewMode == 0) {
        // Side-by-side split view with remapped UVs.
        if (uv.x < 0.5) {
            float2 uvA = float2(uv.x * 2.0, uv.y);
            return float4(sourceA.Sample(sourceA_sampler, uvA).rgb, 1.0);
        } else {
            float2 uvB = float2((uv.x - 0.5) * 2.0, uv.y);
            return float4(sourceB.Sample(sourceB_sampler, uvB).rgb, 1.0);
        }
    }

    if (pc.viewMode == 1) {
        return float4(a, 1.0);
    }

    if (pc.viewMode == 2) {
        return float4(b, 1.0);
    }

    float diff = dot(abs(a - b), float3(0.33333334, 0.33333334, 0.33333334));
    float diffScaled = saturate(diff * pc.diffScale);
    return float4(apply_color_map(diffScaled), 1.0);
}
