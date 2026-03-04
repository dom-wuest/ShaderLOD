// AtomicTrainingSampleBuffer<T, N>
//
// GPU append buffer for training/evaluation sample collection.
//
// Interface contract:
// - `data` stores flattened rows of length `N`
// - `counter` is atomically incremented on each append attempt
// - `maxEntries` is the storage capacity in rows
//
// Concurrency model:
// - Multiple shader invocations can call `append` concurrently
// - Write order is intentionally undefined
// - `append` returns `uint(-1)` when capacity is exceeded
//
// Typical usage:
//   var samples = AtomicTrainingSampleBuffer<float, 5>(tb_data, tb_counter, tb_maxEntries);
//   uint slot = samples.append({u, v, r, g, b});
//   if (slot != uint(-1)) { ... }
//
struct AtomicTrainingSampleBuffer<T : __BuiltinFloatingPointType, let N : int> {
    RWStructuredBuffer<T> data;
    RWByteAddressBuffer counter;
    uint maxEntries;
    

    // Construct a view over caller-provided storage.
    //
    // Parameters:
    // - buf: flattened sample storage (length >= maxEntries * N)
    // - count: single uint byte-address buffer used as atomic append counter
    // - maxEntries: maximum number of logical rows in the buffer
    __init(RWStructuredBuffer<T> buf, RWByteAddressBuffer count, uint maxEntries)
    {
        data = buf;
        counter = count;
        this.maxEntries = maxEntries;
    }

    [mutating]
    // Append one row and return the reserved row index.
    //
    // Returns:
    // - row index in [0, maxEntries) on success
    // - uint(-1) if capacity has been exceeded
    uint append(T[N] entry)
    {
        uint index;
        // Atomically reserve a slot for this invocation.
        counter.InterlockedAdd(0, 1, index);

        if (index >= maxEntries)
            return uint(-1);

        [ForceUnroll]
        for (uint i = 0; i < N; i++)
            data[N * index + i] = entry[i];
        
        return index;
    }

    // Read one logical row by index.
    //
    // Preconditions:
    // - index must refer to a valid row written by `append`
    T[N] get(uint index)
    {
        T[N] entry;
        [ForceUnroll]
        for (uint i = 0; i < N; i++)
            entry[i] = data[N * index + i]; // Read the entry from the buffer
        return entry;
    }
};
