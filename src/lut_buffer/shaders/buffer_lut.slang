// Read-only buffer-backed LUT variants.
//
// Storage layout (C-order, OUT innermost):
//   data[ ((i_0 * R_1 + i_1) * R_2 + ... + i_{IN-1}) * OUT + o ]
//
// `strides[d]` is the element stride along dimension d, already multiplied by OUT.
// That is: strides[IN-1] = OUT, strides[d] = strides[d+1] * R_{d+1}.

__exported import ilut;

struct BufferLUT<T : IFloat, let OUT : int, let IN : int> : ILUT<T, OUT, IN>
{
    StructuredBuffer<T> data;
    int resolutions[IN];
    int strides[IN];
    int n_cells;

    __init(StructuredBuffer<T> data, int resolutions[IN], int strides[IN], int n_cells)
    {
        this.data = data;
        this.resolutions = resolutions;
        this.strides = strides;
        this.n_cells = n_cells;
    }

    // Nearest-cell lookup. Coords in [0,1]^IN.
    T[OUT] lookup(float[IN] coords)
    {
        int idx = 0;
        [ForceUnroll]
        for (int d = 0; d < IN; ++d)
        {
            int r = resolutions[d];
            int i = int(coords[d] * float(r));
            i = clamp(i, 0, r - 1);
            idx += i * strides[d];
        }
        T[OUT] o;
        [ForceUnroll]
        for (int k = 0; k < OUT; ++k)
            o[k] = data[idx + k];
        return o;
    }
};

struct LerpBufferLUT<T : IFloat, let OUT : int, let IN : int> : ILUT<T, OUT, IN>
{
    StructuredBuffer<T> data;
    int resolutions[IN];
    int strides[IN];
    int n_cells;

    __init(StructuredBuffer<T> data, int resolutions[IN], int strides[IN], int n_cells)
    {
        this.data = data;
        this.resolutions = resolutions;
        this.strides = strides;
        this.n_cells = n_cells;
    }

    // Multilinear interpolation between 2^IN neighboring cells (clamp-to-edge).
    // Uses cell-center convention: continuous index c = coords*R - 0.5.
    T[OUT] lookup(float[IN] coords)
    {
        int   i0[IN];
        float f[IN];
        [ForceUnroll]
        for (int d = 0; d < IN; ++d)
        {
            float c  = coords[d] * float(resolutions[d]) - 0.5;
            float fi = floor(c);
            f[d]     = c - fi;
            int i    = int(fi);
            i0[d]    = clamp(i, 0, resolutions[d] - 1);
        }

        T[OUT] acc;
        [ForceUnroll]
        for (int k = 0; k < OUT; ++k)
            acc[k] = T(0);

        const int corners = 1 << IN;
        for (int c = 0; c < corners; ++c)
        {
            int idx   = 0;
            float w   = 1.0;
            [ForceUnroll]
            for (int d = 0; d < IN; ++d)
            {
                int hi  = (c >> d) & 1;
                int id  = i0[d] + hi;
                id      = clamp(id, 0, resolutions[d] - 1);
                idx    += id * strides[d];
                w      *= (hi != 0) ? f[d] : (1.0 - f[d]);
            }
            [ForceUnroll]
            for (int k = 0; k < OUT; ++k)
                acc[k] = acc[k] + T(w) * data[idx + k];
        }
        return acc;
    }
};
