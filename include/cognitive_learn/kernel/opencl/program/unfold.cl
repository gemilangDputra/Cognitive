// Options: -DT=float|double, plus -DCOGNITIVE_FP64 for double.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
// `map` holds, per element of one sample's columns, its index in the image or -1.
__kernel void unfold_gather(__global const T* x, __global const long* map, __global T* y, const ulong length,
                            const ulong volume) {
    const ulong i = get_global_id(0);
    const long at = map[i % length];
    y[i] = at < 0 ? (T)0 : x[(i / length) * volume + at];
}

// The adjoint, one image element at a time: it adds the columns `from[start[e]] .. from[start[e + 1]]`.
__kernel void fold_sum(__global const T* x, __global const long* start, __global const long* from, __global T* y,
                       const ulong volume, const ulong length) {
    const ulong i = get_global_id(0), e = i % volume, base = (i / volume) * length;
    T sum = 0;
    for (long k = start[e]; k < start[e + 1]; ++k) sum += x[base + from[k]];
    y[i] = sum;
}
