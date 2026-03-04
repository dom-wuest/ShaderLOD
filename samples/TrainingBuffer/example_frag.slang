import AtomicTrainingSampleBuffer;
import rng;

RWStructuredBuffer<float> tb_data;
RWByteAddressBuffer tb_counter;
uniform uint tb_maxEntries;
uniform float tb_acceptanceProbability;

struct PC {
    float2 iResolution;
    float2 iMouse;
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

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 fragCoord = input.uv * pc.iResolution;

    var rng = RNG(uint2(fragCoord), uint(pc.iFrame));

    // Create animated gradient pattern
    float r = fragCoord.x / pc.iResolution.x;
    float g = fragCoord.y / pc.iResolution.y;
    float b = sin(pc.iTime) * 0.5 + 0.5;

    // Add mouse influence
    float2 mouseDist = fragCoord - pc.iMouse;
    float mouseInfluence = 1.0 / (1.0 + length(mouseDist) * 0.001);

    var color = float3(
        r + mouseInfluence * 0.1,
        g + mouseInfluence * 0.1,
        b
    );

    // Append UV and color data to the training buffer
    var tb = AtomicTrainingSampleBuffer<float, 5>(tb_data, tb_counter, tb_maxEntries);
    if (rng.next_1d() < tb_acceptanceProbability) 
        tb.append({ input.uv.x, input.uv.y, color.r, color.g, color.b });
    return float4(color, 1.0);
}
