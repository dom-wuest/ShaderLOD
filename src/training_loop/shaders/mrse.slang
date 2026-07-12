import slangpy;

// Mean relative squared error (relMSE): per channel, the squared error is
// normalized by the reference magnitude so bright and dark regions contribute
// comparably. The reference is the ground truth in the denominator. Epsilon
// mirrors the Python-side MRSE_EPSILON in training_loop.metrics — keep in sync.
static const float MRSE_EPSILON = 0.01;

void RelativeSquaredError1(
    float1 reference,
    float1 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    output = (difference * difference) / (reference * reference + MRSE_EPSILON);
}

void RelativeSquaredError2(
    float2 reference,
    float2 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    let relative = (difference * difference) / (reference * reference + MRSE_EPSILON);
    output = (relative.x + relative.y) / 2;
}

void RelativeSquaredError3(
    float3 reference,
    float3 candidate,
    inout float1 output
)
{
    let difference = reference - candidate;
    let relative = (difference * difference) / (reference * reference + MRSE_EPSILON);
    output = (relative.x + relative.y + relative.z) / 3;
}

void RelativeSquaredError4(
    float4 reference,
    float4 candidate,
    inout float1 output
)
{
    let difference = reference.rgb - candidate.rgb;
    let relative = (difference * difference) / (reference.rgb * reference.rgb + MRSE_EPSILON);
    output = (relative.x + relative.y + relative.z) / 3;
}
