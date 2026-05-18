// Generic LUT interface.
//
// All coordinates passed to ILUT.lookup are in the unit hypercube [0,1]^IN.
// Callers working in world space must first transform via Mapping<IN>.map().
//
// T   : scalar element type (float or half)
// OUT : number of output channels stored per cell
// IN  : number of input dimensions
interface ILUT<T : IFloat, let OUT : int, let IN : int>
{
    // Sample the LUT at normalized coords in [0,1]^IN. Returns OUT scalars.
    T[OUT] lookup(float[IN] coords);
}

// Per-dimension affine map from world space to [0,1]^IN.
//
//   normalized = (world - offset) * scale          (optionally clamped to [0,1])
//   world      = normalized / scale + offset
//
// `offset` should be the per-dim domain minimum (lo) and
// `scale`  should be 1 / (hi - lo).
struct Mapping<let IN : int>
{
    float scale[IN];
    float offset[IN];
    int   clamp_enabled;   // 0 or 1

    __init(float scale[IN], float offset[IN], int clamp_enabled)
    {
        this.scale = scale;
        this.offset = offset;
        this.clamp_enabled = clamp_enabled;
    }

    float[IN] map(float[IN] world)
    {
        float[IN] o;
        [ForceUnroll]
        for (int i = 0; i < IN; ++i)
        {
            float v = (world[i] - offset[i]) * scale[i];
            if (clamp_enabled != 0)
                v = clamp(v, 0.0, 1.0);
            o[i] = v;
        }
        return o;
    }

    float[IN] reverse(float[IN] normalized)
    {
        float[IN] o;
        [ForceUnroll]
        for (int i = 0; i < IN; ++i)
            o[i] = normalized[i] / scale[i] + offset[i];
        return o;
    }
};
