// Sampler debug shader.
// Top third: default Sample
// Middle third: forced coarse mips via positive SampleBias
// Bottom third: forced finer mips via negative SampleBias

struct PC {
    float3 iResolution;
    float4 iMouse;
    float iTime;
    int iFrame;
};
ConstantBuffer<PC> pc;

Texture2D<float4> iChannel0;
SamplerState _iChannel0_sampler;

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

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 uv = input.uv;
    float2 tiledUv = uv * float2(16.0, 9.0) - float2(7.5, 4.0);

    float3 base = iChannel0.Sample(_iChannel0_sampler, tiledUv).rgb;
    float3 mipCoarse = iChannel0.SampleLevel(_iChannel0_sampler, tiledUv, 0.0).rgb;
    float3 mipFine = iChannel0.SampleLevel(_iChannel0_sampler, tiledUv, 4.0).rgb;
    

    float3 color = base;
    if (uv.y < 0.33) {
        color = mipFine;
    } else if (uv.y < 0.66) {
        color = mipCoarse;
    }

    return float4(color, 1.0);
}
