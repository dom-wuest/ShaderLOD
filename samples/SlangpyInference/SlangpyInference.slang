// This software contains source code provided by NVIDIA Corporation.
// Adapted from the NVIDIA RTX Neural Shading (RTXNS) SDK samples, see
// ATTRIBUTION.md and LICENSES/NVIDIA_RTX_SDK_LICENSE.txt.

import slangpy;

__exported import NeuralModules;
#include "model_initializer_autogen.h"

struct PC {
    float2 iResolution;
    float2 iMouse;
    float iTime;
    int iFrame;
};
ConstantBuffer<PC> pc;

ByteAddressBuffer weights;

float3 evalModel(float2 uv)
{
    // Auto-generated defines from SlangpyTraining.py
    MODEL_TYPE model = MODEL_INITIALIZER;
    let inputParams = rtxns::CoopVecFromVector<VECTOR_FORMAT>(uv);

    let result = model.forward(inputParams);

    return rtxns::VectorFromCoopVec(result);
}


struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 position: POSITION) {
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv = position * 0.5 + 0.5;
    output.uv.y = 1.0 - output.uv.y; // Flip Y for texture coordinates
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    return float4(evalModel(input.uv), 1.0);
}
