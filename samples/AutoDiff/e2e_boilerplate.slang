// Shared E2E training utilities: Adam optimizer and conversion helpers.
// Import this from generated differentiable shaders.
//
// Exports NeuralModules so the importing shader does not need a separate import.

import slangpy;
__exported import NeuralModules;

struct _RWNDBufferAccessor : optimizers::IBufferAccessor
{
    RWNDBuffer<float, 1> m_buffer;
    __init(RWNDBuffer<float, 1> buf) { m_buffer = buf; }
    float get(uint i)          { return m_buffer[i]; }
    void  set(uint i, float v) { m_buffer[i] = v; }
};

void OptimizerStep(
    RWNDBuffer<float, 1> moments1,
    RWNDBuffer<float, 1> moments2,
    RWNDBuffer<float, 1> paramF,
    RWNDBuffer<half,  1> paramT,
    RWNDBuffer<half,  1> grad,
    uint  idx,
    float learningRate,
    float gradScale,
    int   iteration)
{
    var opt = optimizers::AdamAccessor<_RWNDBufferAccessor>(
        _RWNDBufferAccessor(moments1),
        _RWNDBufferAccessor(moments2),
        learningRate, gradScale);

    float w = paramF[idx];
    float g = (float)grad[idx];
    w = opt.step(w, idx, g, iteration);

    paramF[idx] = w;
    paramT[idx] = (half)w;
    grad[idx]   = 0.0h;
}

float ConvertToFloat(half value) { return (float)value; }
