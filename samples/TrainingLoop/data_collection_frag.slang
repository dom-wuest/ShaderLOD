import AtomicTrainingSampleBuffer;
import rng;

RWStructuredBuffer<float> tb_data;
RWByteAddressBuffer tb_counter;
uniform uint tb_maxEntries;
uniform float tb_acceptanceProbability;

struct PC {
    float3 iResolution;
    float4 iMouse;
    float iTime;
    int iFrame;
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
    return output;
}

float3 synthetic_signal(float2 uv, float timeValue)
{
    float r = 0.5 + 0.5 * sin(6.28318 * (uv.x + 0.25 * timeValue));
    float g = 0.5 + 0.5 * cos(6.28318 * (uv.y + 0.17 * timeValue));
    float b = 0.5 + 0.5 * sin(6.28318 * (uv.x + uv.y + 0.12 * timeValue));
    return saturate(float3(r, g, b));
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float3 color = synthetic_signal(input.uv, pc.iTime);

    uint2 pixelCoord = uint2(input.uv * pc.iResolution.xy);
    var rng = RNG(pixelCoord, uint(pc.iFrame));

    if (rng.next_1d() < tb_acceptanceProbability) {
        var tb = AtomicTrainingSampleBuffer<float, 5>(tb_data, tb_counter, tb_maxEntries);
        tb.append({input.uv.x, input.uv.y, color.r, color.g, color.b});
    }

    return float4(color, 1.0);
}
