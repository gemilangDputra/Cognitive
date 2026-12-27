// Kernels of tensor<T, device::kind::opencl>.
// Options: -DT=<type> -DOP=<number>, plus -DCOGNITIVE_FLOATING for float/double and -DCOGNITIVE_FP64 for double.
// The `convert` kernel needs -DU=<destination type>, and -DCONVERT_SAT=<function> from floating to integer.
// The numbers of OP are the enums in kernel/opencl/opencl.hpp: keep both in the same order.
#if defined(COGNITIVE_FP64) || defined(COGNITIVE_WIDE_FP64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#ifndef OP
#define OP 0
#endif

// Only floating values can be NaN (spelled out so integer builds compile without warnings).
#ifdef COGNITIVE_FLOATING
#define IS_NAN(v) ((v) != (v))
#else
#define IS_NAN(v) 0
#endif

// Storage position of the element with row-major number i in a view of at most 8 dimensions.
ulong position(ulong i, uint rank, ulong8 shape, ulong8 stride, ulong offset) {
    ulong s[8], st[8];
    vstore8(shape, 0, s);
    vstore8(stride, 0, st);
    ulong at = offset;
    for (uint d = rank; d-- > 0;) {
        at += (i % s[d]) * st[d];
        i /= s[d];
    }
    return at;
}

__kernel void fill(__global T* out, const T value, const uint rank, const ulong8 shape,
                   const ulong8 stride, const ulong offset) {
    out[position(get_global_id(0), rank, shape, stride, offset)] = value;
}

T apply_unary(T x) {
    switch (OP) {
        case 0: return x;                                   // identity (copy)
        case 1: return (T)(-x);                             // neg
#ifdef COGNITIVE_FLOATING
        case 2: return fabs(x);                             // abs
#else
        case 2: return x < (T)0 ? (T)(-x) : x;              // abs
#endif
        case 3: return x > (T)0 ? (T)1 : (x < (T)0 ? (T)(-1) : x);   // sign (NaN stays NaN)
        case 4: return (T)(x * x);                          // square
#ifdef COGNITIVE_FLOATING
        case 5: return sqrt(x);
        case 6: return exp(x);
        case 7: return log(x);
        case 8: return floor(x);
        case 9: return ceil(x);
        case 10: return trunc(x);
        case 11: return rint(x);                            // half to even
        case 12: return sin(x);
        case 13: return cos(x);
        case 14: return tan(x);
        case 15: return asin(x);
        case 16: return acos(x);
        case 17: return atan(x);
        case 18: return sinh(x);
        case 19: return cosh(x);
        case 20: return tanh(x);
        case 21: return asinh(x);
        case 22: return acosh(x);
        case 23: return atanh(x);
        case 24: return cbrt(x);
        case 25: return (T)1 / sqrt(x);                     // rsqrt
        case 26: return (T)1 / x;                           // reciprocal
        case 27: return log2(x);
        case 28: return log10(x);
        case 29: return exp2(x);
        case 30: return erf(x);
#endif
        default: return x;
    }
}

__kernel void unary(__global const T* a, __global T* out, const uint rank, const ulong8 shape,
                    const ulong8 a_stride, const ulong a_offset,
                    const ulong8 out_stride, const ulong out_offset) {
    const ulong i = get_global_id(0);
    out[position(i, rank, shape, out_stride, out_offset)] =
        apply_unary(a[position(i, rank, shape, a_stride, a_offset)]);
}

T apply_binary(T x, T y) {
    switch (OP) {
        case 0: return (T)(x + y);
        case 1: return (T)(x - y);
        case 2: return (T)(x * y);
        case 3: return (T)(x / y);
        case 4: return IS_NAN(x) ? x : (IS_NAN(y) ? y : (x < y ? y : x));   // maximum, NaN propagates
        case 5: return IS_NAN(x) ? x : (IS_NAN(y) ? y : (y < x ? y : x));   // minimum
#ifdef COGNITIVE_FLOATING
        case 6: return pow(x, y);
        // Gradient helpers, the same rules as the CPU tensor.
        case 7: return y < x ? (T)1 : (x < y ? (T)0 : (T)0.5);      // share_max
        case 8: return x < y ? (T)1 : (y < x ? (T)0 : (T)0.5);      // share_min
        case 9: return x < y ? (T)0 : (T)1;                         // not_less
        case 10: return (y != y ? x != x : x == y) ? (T)1 : (T)0;   // same_extreme
        case 11: return y == (T)0 ? (T)0 : (T)(y * pow(x, y - (T)1));                 // pow_dx
        case 12: return (x == (T)0 && !(y < (T)0)) ? (T)0 : (T)(pow(x, y) * log(x));  // pow_de
        case 13: return y == (T)0 ? (T)0 : x;                                         // zero_where_zero
#else
        case 14: return (T)(x & y);
        case 15: return (T)(x | y);
        case 16: return (T)(x ^ y);
#endif
        default: return x;
    }
}

__kernel void binary(__global const T* a, __global const T* b, __global T* out, const uint rank,
                     const ulong8 shape, const ulong8 a_stride, const ulong a_offset,
                     const ulong8 b_stride, const ulong b_offset,
                     const ulong8 out_stride, const ulong out_offset) {
    const ulong i = get_global_id(0);
    out[position(i, rank, shape, out_stride, out_offset)] =
        apply_binary(a[position(i, rank, shape, a_stride, a_offset)],
                     b[position(i, rank, shape, b_stride, b_offset)]);
}

// Reductions: OP 0 sum, 1 max, 2 min. As on the CPU, the first NaN wins in max / min.
T combine(T best, T x) {
    if (OP == 0) return (T)(best + x);
    if (IS_NAN(best)) return best;
    if (IS_NAN(x)) return x;
    if (OP == 1) return best < x ? x : best;
    return x < best ? x : best;
}

// Work-item g reduces the elements [g * count / groups, (g + 1) * count / groups); groups <= count.
__kernel void reduce_chunks(__global const T* a, __global T* out, const uint rank, const ulong8 shape,
                            const ulong8 stride, const ulong offset, const ulong count) {
    const ulong g = get_global_id(0);
    const ulong groups = get_global_size(0);
    const ulong begin = g * count / groups;
    const ulong end = (g + 1) * count / groups;
    T result = a[position(begin, rank, shape, stride, offset)];
    for (ulong i = begin + 1; i < end; ++i) result = combine(result, a[position(i, rank, shape, stride, offset)]);
    out[g] = result;
}

// One lane of `extent` elements (`step` apart) per output element; `divisor` is 1 except for a mean.
__kernel void reduce_lanes(__global const T* a, __global T* out, const uint rank, const ulong8 shape,
                           const ulong8 stride, const ulong offset, const ulong extent, const ulong step,
                           const ulong divisor) {
    const ulong i = get_global_id(0);
    const ulong base = position(i, rank, shape, stride, offset);
    T result = (T)0;
    if (extent > 0) result = a[base];
    for (ulong k = 1; k < extent; ++k) result = combine(result, a[base + k * step]);
    if (divisor != 1) result = (T)(result / (T)divisor);
    out[i] = result;
}

__kernel void matmul(__global const T* a, __global const T* b, __global T* out, const uint rank,
                     const ulong8 batch, const ulong8 a_batch_stride, const ulong8 b_batch_stride,
                     const ulong N, const ulong K, const ulong M,
                     const ulong a_offset, const ulong a_row, const ulong a_col,
                     const ulong b_offset, const ulong b_row, const ulong b_col) {
    const ulong i = get_global_id(0);
    const ulong n = i / (M * N);
    const ulong r = (i % (M * N)) / N;
    const ulong c = i % N;
    const ulong a_at = position(n, rank, batch, a_batch_stride, a_offset) + r * a_row;
    const ulong b_at = position(n, rank, batch, b_batch_stride, b_offset) + c * b_col;
    T sum = (T)0;
    for (ulong k = 0; k < K; ++k) sum = (T)(sum + a[a_at + k * a_col] * b[b_at + k * b_row]);
    out[i] = sum;
}

// Backward of max / min along a dimension: the gradient g[i] goes to the first winner of lane i, as on the CPU.
// `out` starts as zeros; each work-item writes only inside its own lane.
__kernel void scatter_extreme(__global const T* a, __global const T* g, __global T* out, const uint rank,
                              const ulong8 shape, const ulong8 a_stride, const ulong a_offset,
                              const ulong8 out_stride, const ulong extent, const ulong a_step, const ulong out_step) {
    const ulong i = get_global_id(0);
    const ulong base = position(i, rank, shape, a_stride, a_offset);
    ulong winner = 0;
    T best = a[base];
    for (ulong k = 1; k < extent; ++k) {
        const T x = a[base + k * a_step];
        if (!IS_NAN(best) && (IS_NAN(x) || (OP == 1 ? best < x : x < best))) { best = x; winner = k; }
    }
    out[position(i, rank, shape, out_stride, 0) + winner * out_step] = g[i];
}

// Comparisons and logic: the result is one byte, 1 for true and 0 for false.
uchar apply_compare(T x, T y) {
    switch (OP) {
        case 0: return x == y;
        case 1: return x != y;
        case 2: return x < y;
        case 3: return x > y;
        case 4: return x <= y;
        case 5: return x >= y;
        case 6: return (x != (T)0) && (y != (T)0);
        case 7: return (x != (T)0) || (y != (T)0);
        default: return 0;
    }
}

// `out` is packed row-major.
__kernel void compare(__global const T* a, __global const T* b, __global uchar* out, const uint rank,
                      const ulong8 shape, const ulong8 a_stride, const ulong a_offset,
                      const ulong8 b_stride, const ulong b_offset) {
    const ulong i = get_global_id(0);
    out[i] = apply_compare(a[position(i, rank, shape, a_stride, a_offset)],
                           b[position(i, rank, shape, b_stride, b_offset)]);
}

// argmax (OP 1) / argmin (OP 2): the first of equal values wins, the first NaN beats every number.
bool replaces(T best, T x) {
    if (IS_NAN(best)) return false;
    if (IS_NAN(x)) return true;
    return OP == 1 ? best < x : x < best;
}

// Work-item g writes the winner's row-major index among [g * count / groups, (g + 1) * count / groups).
__kernel void arg_chunks(__global const T* a, __global long* out, const uint rank, const ulong8 shape,
                         const ulong8 stride, const ulong offset, const ulong count) {
    const ulong g = get_global_id(0);
    const ulong groups = get_global_size(0);
    const ulong begin = g * count / groups;
    const ulong end = (g + 1) * count / groups;
    ulong winner = begin;
    T best = a[position(begin, rank, shape, stride, offset)];
    for (ulong i = begin + 1; i < end; ++i) {
        const T x = a[position(i, rank, shape, stride, offset)];
        if (replaces(best, x)) { best = x; winner = i; }
    }
    out[g] = (long)winner;
}

// Picks among the winners of the chunks (one work-item, in order).
__kernel void arg_final(__global const T* a, __global const long* winners, __global long* out, const uint rank,
                        const ulong8 shape, const ulong8 stride, const ulong offset, const ulong groups) {
    long winner = winners[0];
    T best = a[position((ulong)winner, rank, shape, stride, offset)];
    for (ulong g = 1; g < groups; ++g) {
        const T x = a[position((ulong)winners[g], rank, shape, stride, offset)];
        if (replaces(best, x)) { best = x; winner = winners[g]; }
    }
    out[0] = winner;
}

__kernel void arg_lanes(__global const T* a, __global long* out, const uint rank, const ulong8 shape,
                        const ulong8 stride, const ulong offset, const ulong extent, const ulong step) {
    const ulong i = get_global_id(0);
    const ulong base = position(i, rank, shape, stride, offset);
    ulong winner = 0;
    T best = a[base];
    for (ulong k = 1; k < extent; ++k) {
        const T x = a[base + k * step];
        if (replaces(best, x)) { best = x; winner = k; }
    }
    out[i] = (long)winner;
}

#ifdef U
__kernel void convert(__global const T* a, __global U* out, const uint rank, const ulong8 shape,
                      const ulong8 stride, const ulong offset) {
    const ulong i = get_global_id(0);
    const T x = a[position(i, rank, shape, stride, offset)];
#ifdef CONVERT_SAT
    out[i] = IS_NAN(x) ? (U)0 : CONVERT_SAT(x);   // toward zero
#else
    out[i] = (U)x;
#endif
}
#endif

// ---- contiguous fast path: element i of the view is at offset + i, no division needed -----------
__kernel void unary_flat(__global const T* a, __global T* out, const ulong a_offset, const ulong out_offset) {
    const size_t i = get_global_id(0);
    out[out_offset + i] = apply_unary(a[a_offset + i]);
}

__kernel void binary_flat(__global const T* a, __global const T* b, __global T* out, const ulong a_offset,
                          const ulong b_offset, const ulong out_offset) {
    const size_t i = get_global_id(0);
    out[out_offset + i] = apply_binary(a[a_offset + i], b[b_offset + i]);
}

__kernel void compare_flat(__global const T* a, __global const T* b, __global uchar* out, const ulong a_offset,
                           const ulong b_offset) {
    const size_t i = get_global_id(0);
    out[i] = apply_compare(a[a_offset + i], b[b_offset + i]);
}

// ---- with a number: passed by value, so no buffer is made for it. `reversed` is `s OP a`. --------
__kernel void binary_scalar(__global const T* a, const T s, const uint reversed, __global T* out, const uint rank,
                            const ulong8 shape, const ulong8 a_stride, const ulong a_offset,
                            const ulong8 out_stride, const ulong out_offset) {
    const ulong i = get_global_id(0);
    const T x = a[position(i, rank, shape, a_stride, a_offset)];
    out[position(i, rank, shape, out_stride, out_offset)] = reversed ? apply_binary(s, x) : apply_binary(x, s);
}

__kernel void binary_scalar_flat(__global const T* a, const T s, const uint reversed, __global T* out,
                                 const ulong a_offset, const ulong out_offset) {
    const size_t i = get_global_id(0);
    const T x = a[a_offset + i];
    out[out_offset + i] = reversed ? apply_binary(s, x) : apply_binary(x, s);
}

__kernel void compare_scalar(__global const T* a, const T s, __global uchar* out, const uint rank,
                             const ulong8 shape, const ulong8 a_stride, const ulong a_offset) {
    const ulong i = get_global_id(0);
    out[i] = apply_compare(a[position(i, rank, shape, a_stride, a_offset)], s);
}

__kernel void compare_scalar_flat(__global const T* a, const T s, __global uchar* out, const ulong a_offset) {
    const size_t i = get_global_id(0);
    out[i] = apply_compare(a[a_offset + i], s);
}

// ---- multi-level reductions --------------------------------------------------------------------
// As reduce_chunks, but work-item g takes elements g, g + groups, ...: neighbouring work-items then
// read neighbouring addresses, which GPUs coalesce.
__kernel void reduce_strided(__global const T* a, __global T* out, const uint rank, const ulong8 shape,
                             const ulong8 stride, const ulong offset, const ulong count) {
    const ulong g = get_global_id(0);
    const ulong groups = get_global_size(0);
    T result = a[position(g, rank, shape, stride, offset)];
    for (ulong i = g + groups; i < count; i += groups) result = combine(result, a[position(i, rank, shape, stride, offset)]);
    out[g] = result;
}

// Work-item (lane, c) reduces part c of a lane; reduce_lanes then combines the `chunks` parts.
__kernel void reduce_lane_chunks(__global const T* a, __global T* out, const uint rank, const ulong8 shape,
                                 const ulong8 stride, const ulong offset, const ulong extent, const ulong step,
                                 const ulong chunks) {
    const ulong i = get_global_id(0);
    const ulong base = position(i / chunks, rank, shape, stride, offset);
    const ulong c = i % chunks;
    const ulong begin = c * extent / chunks;
    const ulong end = (c + 1) * extent / chunks;
    T result = a[base + begin * step];
    for (ulong k = begin + 1; k < end; ++k) result = combine(result, a[base + k * step]);
    out[i] = result;
}

__kernel void arg_lane_chunks(__global const T* a, __global long* out, const uint rank, const ulong8 shape,
                              const ulong8 stride, const ulong offset, const ulong extent, const ulong step,
                              const ulong chunks) {
    const ulong i = get_global_id(0);
    const ulong base = position(i / chunks, rank, shape, stride, offset);
    const ulong c = i % chunks;
    const ulong end = (c + 1) * extent / chunks;
    ulong winner = c * extent / chunks;
    T best = a[base + winner * step];
    for (ulong k = winner + 1; k < end; ++k) {
        const T x = a[base + k * step];
        if (replaces(best, x)) { best = x; winner = k; }
    }
    out[i] = (long)winner;
}

__kernel void arg_lanes_final(__global const T* a, __global const long* winners, __global long* out,
                              const uint rank, const ulong8 shape, const ulong8 stride, const ulong offset,
                              const ulong step, const ulong chunks) {
    const ulong i = get_global_id(0);
    const ulong base = position(i, rank, shape, stride, offset);
    long winner = winners[i * chunks];
    T best = a[base + (ulong)winner * step];
    for (ulong c = 1; c < chunks; ++c) {
        const long k = winners[i * chunks + c];
        const T x = a[base + (ulong)k * step];
        if (replaces(best, x)) { best = x; winner = k; }
    }
    out[i] = winner;
}

// ---- tiled matrix product ----------------------------------------------------------------------
// A TS x TS work-group computes one TS x TS block of the result. For every TS steps of K it loads one
// tile of A and one of B into local memory, so each global element is read once per block instead of
// once per output element. The terms are added in the same order as in `matmul`.
#ifdef TS
__kernel void matmul_tiled(__global const T* a, __global const T* b, __global T* out, const uint rank,
                           const ulong8 batch, const ulong8 a_batch_stride, const ulong8 b_batch_stride,
                           const ulong N, const ulong K, const ulong M,
                           const ulong a_offset, const ulong a_row, const ulong a_col,
                           const ulong b_offset, const ulong b_row, const ulong b_col,
                           __local T* a_tile, __local T* b_tile) {
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    const ulong c = get_global_id(0);
    const ulong r = get_global_id(1);
    const ulong n = get_global_id(2);
    const ulong a_at = position(n, rank, batch, a_batch_stride, a_offset);
    const ulong b_at = position(n, rank, batch, b_batch_stride, b_offset);
    T sum = (T)0;
    for (ulong kk = 0; kk < K; kk += TS) {
        const uint kc = (uint)min((ulong)TS, K - kk);
        a_tile[ly * TS + lx] = (r < M && lx < kc) ? a[a_at + r * a_row + (kk + lx) * a_col] : (T)0;
        b_tile[ly * TS + lx] = (ly < kc && c < N) ? b[b_at + (kk + ly) * b_row + c * b_col] : (T)0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < kc; ++k) sum = (T)(sum + a_tile[ly * TS + k] * b_tile[k * TS + lx]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < M && c < N) out[(n * M + r) * N + c] = sum;
}
#endif

// ---- factories: the values are computed on the device ------------------------------------------
#ifdef COGNITIVE_FLOATING
// WIDE is the type the positions are computed in: double when the device has it.
#ifndef WIDE
#define WIDE T
#endif
__kernel void range(__global T* out, const WIDE start, const WIDE step, const ulong last, const T stop) {
    const ulong i = get_global_id(0);
    out[i] = i == last ? stop : (T)(start + (WIDE)i * step);
}
#else
// Modulo 2^64, then narrowed: exact for every value that fits in T.
__kernel void range_int(__global T* out, const ulong start, const ulong step) {
    const ulong i = get_global_id(0);
    out[i] = (T)(start + i * step);
}
#endif

// Philox 4x32-10 (Salmon et al., SC'11): 128 random bits from (key, counter), with no shared state.
uint4 philox(ulong key, ulong counter) {
    uint4 x = (uint4)((uint)counter, (uint)(counter >> 32), 0u, 0u);
    uint2 k = (uint2)((uint)key, (uint)(key >> 32));
    for (int round_ = 0; round_ < 10; ++round_) {
        const uint hi0 = mul_hi(0xD2511F53u, x.s0), lo0 = 0xD2511F53u * x.s0;
        const uint hi1 = mul_hi(0xCD9E8D57u, x.s2), lo1 = 0xCD9E8D57u * x.s2;
        x = (uint4)(hi1 ^ x.s1 ^ k.s0, lo1, hi0 ^ x.s3 ^ k.s1, lo0);
        k += (uint2)(0x9E3779B9u, 0xBB67AE85u);
    }
    return x;
}

#ifdef COGNITIVE_FLOATING
// One Philox block gives several values, so work-item i fills elements i * PER ... i * PER + PER - 1.
#ifdef COGNITIVE_FP64
#define PER 2
// Uniform values in [0, 1) with all the bits T can hold.
void uniforms(ulong key, ulong counter, T* u) {
    const uint4 x = philox(key, counter);
    u[0] = (T)(upsample(x.s0, x.s1) >> 11) * (T)0x1.0p-53;
    u[1] = (T)(upsample(x.s2, x.s3) >> 11) * (T)0x1.0p-53;
}
#else
#define PER 4
void uniforms(ulong key, ulong counter, T* u) {
    const uint4 x = philox(key, counter);
    vstore4(convert_float4(x >> 8u) * 0x1.0p-24f, 0, u);
}
#endif

__kernel void random_uniform(__global T* out, const ulong key, const T low, const T high, const ulong count) {
    const ulong i = get_global_id(0);
    T u[PER];
    uniforms(key, i, u);
    for (uint j = 0; j < PER && i * PER + j < count; ++j) {
        const T value = low * ((T)1 - u[j]) + high * u[j];   // high - low may overflow
        out[i * PER + j] = (value >= low && value < high) ? value : low;
    }
}

__kernel void random_normal(__global T* out, const ulong key, const T mean, const T stddev, const ulong count) {
    const ulong i = get_global_id(0);
    T u[PER];
    uniforms(key, i, u);
    for (uint j = 0; j < PER; j += 2) {   // Box-Muller: two uniform values give two normal ones
        const T radius = stddev * sqrt((T)-2 * log((T)1 - u[j]));
        const T angle = (T)6.283185307179586476925 * u[j + 1];
        if (i * PER + j < count) out[i * PER + j] = mean + radius * cos(angle);
        if (i * PER + j + 1 < count) out[i * PER + j + 1] = mean + radius * sin(angle);
    }
}
#else
__kernel void random_int(__global T* out, const ulong key, const ulong low, const ulong span) {
    const ulong i = get_global_id(0);
    const uint4 x = philox(key, i);
    out[i] = (T)(low + upsample(x.s0, x.s1) % span);
}
#endif
