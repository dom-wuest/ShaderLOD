// TrainingSampleBuffer<T, N>
//
// Read-only fixed-size dataset buffer used during optimization and evaluation.
//
// - `data` stores flattened rows of length `N`
// - `maxEntries` stores the number of rows in the dataset
//
// Typical usage:
//   float[5] row = dataset.get(sampleIndex);
//
struct TrainingSampleBuffer<T : __BuiltinFloatingPointType, let N : int>
{
    StructuredBuffer<T> data;
    uint maxEntries;

    __init(StructuredBuffer<T> buf, uint maxEntries)
    {
        data = buf;
        this.maxEntries = maxEntries;
    }

    // Return one logical row by index.
    // Preconditions: index < maxEntries.
    T[N] get(uint index)
    {
        T[N] entry;
        [ForceUnroll]
        for (uint i = 0; i < N; ++i)
            entry[i] = data[N * index + i];
        return entry;
    }
};
