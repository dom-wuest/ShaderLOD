import slangpy;
__exported import AtomicTrainingSampleBuffer;

void DrawToTexture(RWTexture2D<float4> outputTex, AtomicTrainingSampleBuffer<float, 5> trainBuf, uint index) {
    var data = trainBuf.get(index);
    var uv = float2(data[0], data[1]);
    var color = float3(data[2], data[3], data[4]);
    uint width, height;
    outputTex.GetDimensions(width, height);
    uint2 pixelCoord = uint2(uv * float2(width, height));
    
    outputTex.Store(pixelCoord, float4(color, 1.0));
}

float2 GetElem(AtomicTrainingSampleBuffer<float, 5> trainBuf, uint index) {
    var data = trainBuf.get(index);
    return float2(data[0], data[1]);
}

float3 GetColor(AtomicTrainingSampleBuffer<float, 5> trainBuf, uint index) {
    var data = trainBuf.get(index);
    return float3(data[2], data[3], data[4]);
}