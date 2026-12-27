// Options: -DT=float|double, plus -DCOGNITIVE_FP64 for double.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#define BITS ulong
#define SWAP atom_cmpxchg
#else
#define BITS uint
#define SWAP atomic_cmpxchg
#endif

// out[i, j] = a[ids[i], j]; a row outside [0, rows) gives NaN.
__kernel void take_rows(__global const T* a, __global const long* ids, __global T* out, const ulong rows,
                        const ulong width) {
    const ulong n = get_global_id(0);
    const long row = ids[n / width];
    out[n] = (row < 0 || (ulong)row >= rows) ? (T)NAN : a[(ulong)row * width + n % width];
}

// out[ids[i], j] += a[i, j]; repeated rows accumulate. Rows outside [0, rows) and `skip` are ignored.
__kernel void add_rows(__global const T* a, __global const long* ids, __global T* out, const ulong rows,
                       const ulong width, const long skip) {
    const ulong n = get_global_id(0);
    const long row = ids[n / width];
    if (row < 0 || (ulong)row >= rows || row == skip) return;
    volatile __global BITS* target = (volatile __global BITS*)(out + (ulong)row * width + n % width);
    union { BITS bits; T value; } before, after;
    do {
        before.bits = *target;
        after.value = before.value + a[n];
    } while (SWAP(target, before.bits, after.bits) != before.bits);
}
