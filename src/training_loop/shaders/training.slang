// SPDX-License-Identifier: Apache-2.0
// This software contains source code provided by NVIDIA Corporation.
// Adapted from the NVIDIA RTX Neural Shading (RTXNS) SDK samples, see
// ATTRIBUTION.md and LICENSES/NVIDIA_RTX_SDK_LICENSE.txt.

import slangpy;

__exported import NeuralModules;
__exported import Loss;
__exported import Optimizers;
__exported import TrainingSampleBuffer;

struct RWNDBufferAccessor : optimizers::IBufferAccessor
{
    RWNDBuffer<float, 1> m_buffer;

    __init(RWNDBuffer<float, 1> buffer)
    {
        m_buffer = buffer;
    }

    float get(uint index)
    {
        return m_buffer[index];
    }

    void set(uint index, float value)
    {
        m_buffer[index] = value;
    }
};

void OptimizerStep(
    RWNDBuffer<float, 1> moments1,
    RWNDBuffer<float, 1> moments2,
    RWNDBuffer<float, 1> paramF,
    RWNDBuffer<half, 1> paramT,
    RWNDBuffer<half, 1> grad,
    uint idx,
    float learningRate,
    float gradScale,
    int iteration)
{
    var optimizer = optimizers::AdamAccessor<RWNDBufferAccessor>(
        RWNDBufferAccessor(moments1),
        RWNDBufferAccessor(moments2),
        learningRate,
        gradScale);

    float parameter = paramF[idx];
    float gradient = (float)grad[idx];

    parameter = optimizer.step(parameter, idx, gradient, iteration);

    paramF[idx] = parameter;
    paramT[idx] = (half)parameter;
    grad[idx] = 0.0h;
}

float ConvertToFloat(half value)
{
    return (float)value;
}

[Differentiable]
CoopVec<half, NumOutputs> EvalModel<
    let NumInputs : int,
    let NumOutputs : int,
    Model : rtxns::IModule<half, NumInputs, NumOutputs>>(
    Model model,
    no_diff float input[NumInputs])
{
    var inputVec = rtxns::CoopVecFromArray<half, NumInputs>(input);
    return model.forward(inputVec);
}

void DecodeSample<let NumInputs : int, let NumOutputs : int>(
    float[NumInputs + NumOutputs] sample,
    out float input[NumInputs],
    out float target[NumOutputs])
{
    [ForceUnroll]
    for (int i = 0; i < NumInputs; ++i)
        input[i] = sample[i];

    [ForceUnroll]
    for (int j = 0; j < NumOutputs; ++j)
        target[j] = sample[NumInputs + j];
}

void TrainBatch<
    let NumInputs : int,
    let NumOutputs : int,
    Model : rtxns::IModule<half, NumInputs, NumOutputs>,
    Loss : rtxns::mlp::ILoss<float, NumOutputs>>(
    Model model,
    TrainingSampleBuffer<float, NumInputs + NumOutputs> dataset,
    NDBuffer<uint, 1> epochIndices,
    RWNDBuffer<float, 1> sampleLoss,
    uint batchOffset,
    uint sampleSlot,
    float lossScale)
{
    uint sampleIndex = epochIndices[batchOffset + sampleSlot];
    float[NumInputs + NumOutputs] packed = dataset.get(sampleIndex);

    float input[NumInputs];
    float target[NumOutputs];
    DecodeSample<NumInputs, NumOutputs>(packed, input, target);

    var predicted = EvalModel(model, input);

    CoopVec<float, NumOutputs> predictedF = CoopVec<float, NumOutputs>(0.0f);
    [ForceUnroll]
    for (int i = 0; i < NumOutputs; ++i)
        predictedF[i] = predicted[i].toFloat();

    var targetF = rtxns::CoopVecFromArray<float, NumOutputs>(target);
    var lossValue = Loss.value(targetF, predictedF, CoopVec<float, NumOutputs>(1.0f));
    float lossScalar = 0.0f;
    [ForceUnroll]
    for (int i = 0; i < NumOutputs; ++i)
        lossScalar += lossValue[i];
    sampleLoss[batchOffset + sampleSlot] = lossScalar / float(NumOutputs);

    var lossDeriv = Loss.deriv(targetF, predictedF, CoopVec<float, NumOutputs>(lossScale));

    CoopVec<half, NumOutputs> lossDerivT = CoopVec<half, NumOutputs>(0.0h);
    [ForceUnroll]
    for (int i = 0; i < NumOutputs; ++i)
        lossDerivT[i] = (half)lossDeriv[i];

    bwd_diff(EvalModel)(model, input, lossDerivT);
}

void EvalDatasetLoss<
    let NumInputs : int,
    let NumOutputs : int,
    Model : rtxns::IModule<half, NumInputs, NumOutputs>,
    Loss : rtxns::mlp::ILoss<float, NumOutputs>>(
    Model model,
    TrainingSampleBuffer<float, NumInputs + NumOutputs> dataset,
    RWNDBuffer<float, 1> sampleLoss,
    uint sampleIndex)
{
    float[NumInputs + NumOutputs] packed = dataset.get(sampleIndex);

    float input[NumInputs];
    float target[NumOutputs];
    DecodeSample<NumInputs, NumOutputs>(packed, input, target);

    var predicted = EvalModel(model, input);

    CoopVec<float, NumOutputs> predictedF = CoopVec<float, NumOutputs>(0.0f);
    [ForceUnroll]
    for (int i = 0; i < NumOutputs; ++i)
        predictedF[i] = predicted[i].toFloat();

    var targetF = rtxns::CoopVecFromArray<float, NumOutputs>(target);
    var lossValue = Loss.value(targetF, predictedF, CoopVec<float, NumOutputs>(1.0f));

    float lossScalar = 0.0f;
    [ForceUnroll]
    for (int i = 0; i < NumOutputs; ++i)
        lossScalar += lossValue[i];

    sampleLoss[sampleIndex] = lossScalar / float(NumOutputs);
}
