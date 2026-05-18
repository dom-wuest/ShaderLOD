// Writable buffer-backed LUT. Use during fill stage; convert to BufferLUT
// or LerpBufferLUT (sharing the same underlying buffer) for sampling.
//
// Layout matches BufferLUT: C-order, OUT innermost, strides include the OUT factor.

__exported import ilut;

struct FillableBufferLUT<T : IFloat, let OUT : int, let IN : int>
{
    RWStructuredBuffer<T> data;
    int resolutions[IN];
    int strides[IN];
    int n_cells;

    __init(RWStructuredBuffer<T> data, int resolutions[IN], int strides[IN], int n_cells)
    {
        this.data = data;
        this.resolutions = resolutions;
        this.strides = strides;
        this.n_cells = n_cells;
    }

    // Map a linear cell index (C-order) to the cell-center coord in [0,1]^IN.
    // Apply Mapping<IN>.reverse() if you need world coordinates.
    float[IN] to_coord(uint idx)
    {
        float[IN] coord;
        uint rem = idx;
        [ForceUnroll]
        for (int d = 0; d < IN; ++d)
        {
            // strides[d] is in T-elements; convert back to cell-stride by /OUT.
            uint cell_stride = uint(strides[d]) / uint(OUT);
            uint i_d = rem / cell_stride;
            rem      = rem - i_d * cell_stride;
            coord[d] = (float(i_d) + 0.5) / float(resolutions[d]);
        }
        return coord;
    }

    // Write OUT values to the cell at linear index `idx`.
    void fill(uint idx, T[OUT] value)
    {
        uint base = idx * uint(OUT);
        [ForceUnroll]
        for (int k = 0; k < OUT; ++k)
            data[base + k] = value[k];
    }
};
