struct TrainingBuffer<T : __BuiltinFloatingPointType, let N : int> {
    RWStructuredBuffer<T> data;
    RWByteAddressBuffer counter;
    uint maxEntries;
    

    __init(RWStructuredBuffer<T> buf, RWByteAddressBuffer count, uint maxEntries)
    {
        data = buf;
        counter = count;
        this.maxEntries = maxEntries;
    }

    [mutating]
    uint append(T[N] entry)
    {
        uint index;
        counter.InterlockedAdd(0, 1, index); // Atomically increment and get the next index

        if (index >= maxEntries)
            return -1; // Buffer is full, handle as needed (e.g., return an error code)

        [ForceUnroll]
        for (uint i = 0; i < N; i++)
            data[N * index + i] = entry[i]; // Write the entry to the buffer
        
        return index;
    }

    T[N] get(uint index)
    {
        T[N] entry;
        [ForceUnroll]
        for (uint i = 0; i < N; i++)
            entry[i] = data[N * index + i]; // Read the entry from the buffer
        return entry;
    }
};