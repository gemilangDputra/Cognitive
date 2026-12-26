// Kernels of tensor<T, device::kind::opencl>.
// Options: -DT=<type> -DOP=<number>, plus -DCOGNITIVE_FLOATING for float/double and -DCOGNITIVE_FP64 for double.
// The `convert` kernel needs -DU=<destination type>.
// The numbers of OP are the enums in kernel/opencl/opencl.hpp: keep both in the same order.
#ifdef COGNITIVE_FP64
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
    out[i] = (U)a[position(i, rank, shape, stride, offset)];
}
#endif
