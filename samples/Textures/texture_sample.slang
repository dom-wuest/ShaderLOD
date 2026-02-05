// Simple gradient shader for demonstration
// Displays a color gradient based on mouse position and time

struct PC {
    float2 iResolution;
    float2 iMouse;
    float iTime;
    int iFrame;
};
ConstantBuffer<PC> pc;

Texture2D<float4> iChannel0;
SamplerState iChannel0_sampler;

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
    float2 fragCoord = input.uv * pc.iResolution;
    
    return iChannel0.Sample(iChannel0_sampler, input.uv);
}
