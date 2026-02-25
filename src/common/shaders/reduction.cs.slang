/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/

extern static const int CHANNELS = 4; // Number of channels to reduce. Default to 4 for RGBA reduction.
typedef vector<float, CHANNELS> DataType;

groupshared DataType gIntermediateCache[32];

/**
 * Performs reduction within a thread group and writes single result to the results buffer at 'dstIdx'.
 */
void reduceSum(DataType value, uint dstIdx, uint groupThreadIdx, RWStructuredBuffer<DataType> gResult)
{
    // Add all elements within warp. Store result to shared memory.
    {
        value = WaveActiveSum(value);
        if (WaveIsFirstLane())
            gIntermediateCache[groupThreadIdx / 32] = value;
    }
    GroupMemoryBarrierWithGroupSync();

    // Add all elements produced by the warps.
    if (groupThreadIdx < 32)
    {
        value = gIntermediateCache[groupThreadIdx];
        value = WaveActiveSum(value);

        if (groupThreadIdx == 0)
            gResult[dstIdx] = value;
    }
}

[shader("compute")]
[numthreads(32, 32, 1)]
void initialPass(
    uint3 globalThreadId: SV_DispatchThreadID, 
    uint groupThreadIdx: SV_GroupIndex, 
    uint3 groupId: SV_GroupID,
    uniform uint2 gResolution,
    uniform uint2 gNumTiles,
    Texture2D<DataType> gInput,
    RWStructuredBuffer<DataType> gResult)
{
    const uint2 pixelCoords = globalThreadId.xy;
    const uint tileIdx = groupId.y * gNumTiles.x + groupId.x;

    // Load input from texture in tiles of 32x32 pixels.
    DataType value = 0;
    if (all(pixelCoords < gResolution))
        value = gInput[pixelCoords];

    reduceSum(value, tileIdx, groupThreadIdx, gResult);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void finalPass(
    uint3 globalThreadId: SV_DispatchThreadID,
    uint groupThreadIdx: SV_GroupIndex,
    uint3 groupId: SV_GroupID,
    uniform uint gElems,
    StructuredBuffer<DataType> gInput,
    RWStructuredBuffer<DataType> gResult)
{
    // Load input from buffer written in previous pass.
    DataType value = 0;
    if (globalThreadId.x < gElems)
        value = gInput[globalThreadId.x];

    reduceSum(value, groupId.x, groupThreadIdx, gResult);
}