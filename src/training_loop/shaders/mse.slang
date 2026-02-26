import slangpy;

void MeanSquaredError1(
    float1 reference,
    float1 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    output = difference * difference;
}

void MeanSquaredError2(
    float2 reference,
    float2 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    output = dot(difference, difference) / 2;
}

void MeanSquaredError3(
    float3 reference,
    float3 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    output = dot(difference, difference) / 3;
}

void MeanSquaredError4(
    float4 reference,
    float4 candidate,
    inout float1 output
)
{
    let difference = reference.rgb - candidate.rgb;
    output = dot(difference, difference) / 3;
}
