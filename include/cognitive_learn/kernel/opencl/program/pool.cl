// Options: -DT=float|double, plus -DCOGNITIVE_FP64 for double.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#define VOL(v) ((v).s0 * (v).s1 * (v).s2)
#define GEOMETRY const ulong4 in, const ulong4 ker, const ulong4 outs, const ulong4 stride, const ulong4 pad, \
    const ulong4 dil, const uint include_pad

// `best` (max only) gets the input index of the winner: the first largest, or the first NaN.
__kernel void pool_forward(__global const T* x, __global T* y, __global long* best, const uint is_max, GEOMETRY) {
    const ulong i = get_global_id(0), ov = VOL(outs), o = i % ov, base = (i / ov) * VOL(in);
    const ulong at[3] = {o / (outs.s1 * outs.s2), (o / outs.s2) % outs.s1, o % outs.s2};
    const ulong start[3] = {at[0] * stride.s0, at[1] * stride.s1, at[2] * stride.s2};
    const ulong size[3] = {in.s0, in.s1, in.s2}, k[3] = {ker.s0, ker.s1, ker.s2};
    const ulong p[3] = {pad.s0, pad.s1, pad.s2};
    ulong cells = 1;
    for (int d = 0; d < 3; ++d) {
        const ulong end = size[d] + 2 * p[d];
        cells *= start[d] + k[d] <= end ? k[d] : end - start[d];
    }
    T sum = 0, top = 0;
    ulong count = 0;
    long winner = -1;
    for (ulong a = 0; a < ker.s0; ++a) {
        const long d = (long)(start[0] + a * dil.s0) - (long)pad.s0;
        if (d < 0 || d >= (long)in.s0) continue;
        for (ulong b = 0; b < ker.s1; ++b) {
            const long h = (long)(start[1] + b * dil.s1) - (long)pad.s1;
            if (h < 0 || h >= (long)in.s1) continue;
            for (ulong c = 0; c < ker.s2; ++c) {
                const long w = (long)(start[2] + c * dil.s2) - (long)pad.s2;
                if (w < 0 || w >= (long)in.s2) continue;
                const ulong index = base + (d * in.s1 + h) * in.s2 + w;
                const T v = x[index];
                sum += v;
                ++count;
                if (winner < 0 || (top == top && (v != v || top < v))) { winner = index; top = v; }
            }
        }
    }
    if (is_max) { y[i] = top; best[i] = winner; }
    else y[i] = sum / (T)(include_pad ? cells : count);
}

// Every input element collects from the windows that hold it, so no atomics are needed.
__kernel void pool_backward(__global const T* gy, __global const long* best, __global T* gx, const uint is_max, GEOMETRY) {
    const ulong i = get_global_id(0), iv = VOL(in), ov = VOL(outs), e = i % iv, base = (i / iv) * ov;
    const long at[3] = {(long)(e / (in.s1 * in.s2)), (long)((e / in.s2) % in.s1), (long)(e % in.s2)};
    const ulong size[3] = {in.s0, in.s1, in.s2}, k[3] = {ker.s0, ker.s1, ker.s2}, count_o[3] = {outs.s0, outs.s1, outs.s2};
    const ulong s[3] = {stride.s0, stride.s1, stride.s2}, p[3] = {pad.s0, pad.s1, pad.s2}, dl[3] = {dil.s0, dil.s1, dil.s2};
    T sum = 0;
    for (ulong a = 0; a < ker.s0; ++a)
    for (ulong b = 0; b < ker.s1; ++b)
    for (ulong c = 0; c < ker.s2; ++c) {
        const ulong cell[3] = {a, b, c};
        ulong o = 0, padded = 1, real = 1;
        bool holds = true;
        for (int d = 0; d < 3; ++d) {
            const long from = at[d] + (long)p[d] - (long)(cell[d] * dl[d]);
            if (from < 0 || from % (long)s[d] != 0 || from / (long)s[d] >= (long)count_o[d]) { holds = false; break; }
            o = o * count_o[d] + from / (long)s[d];
            const ulong end = size[d] + 2 * p[d];
            padded *= (ulong)from + k[d] <= end ? k[d] : end - from;
            // cells of this window on real input (average pooling has no dilation)
            const long lo = max(from - (long)p[d], 0L), hi = min(from - (long)p[d] + (long)k[d], (long)size[d]);
            real *= (ulong)max(hi - lo, 0L);
        }
        if (!holds) continue;
        if (is_max) { if (best[base + o] == (long)i) sum += gy[base + o]; }
        else sum += gy[base + o] / (T)(include_pad ? padded : real);
    }
    gx[i] = sum;
}
