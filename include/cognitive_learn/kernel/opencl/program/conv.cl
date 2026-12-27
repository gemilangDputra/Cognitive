// Options: -DT=float|double, plus -DCOGNITIVE_FP64 for double.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
// Sizes are {depth, height, width, unused}; `ch` is {cin, cout, channels in per group, channels out per group}.
#define GEOMETRY const ulong4 in, const ulong4 ker, const ulong4 outs, const ulong4 stride, const ulong4 pad, \
    const ulong4 dil, const ulong4 ch
#define VOL(v) ((v).s0 * (v).s1 * (v).s2)

__kernel void conv_forward(__global const T* x, __global const T* w, __global T* y, GEOMETRY) {
    const ulong i = get_global_id(0), ov = VOL(outs), iv = VOL(in), kv = VOL(ker);
    const ulong o = i % ov, co = (i / ov) % ch.s1, n = i / (ov * ch.s1), g = co / ch.s3;
    const long od = o / (outs.s1 * outs.s2), oh = (o / outs.s2) % outs.s1, ow = o % outs.s2;
    T sum = 0;
    for (ulong cg = 0; cg < ch.s2; ++cg) {
        __global const T* src = x + (n * ch.s0 + g * ch.s2 + cg) * iv;
        __global const T* wk = w + (co * ch.s2 + cg) * kv;
        for (ulong kd = 0; kd < ker.s0; ++kd) {
            const long d = od * (long)stride.s0 + (long)(kd * dil.s0) - (long)pad.s0;
            if (d < 0 || d >= (long)in.s0) continue;
            for (ulong kh = 0; kh < ker.s1; ++kh) {
                const long h = oh * (long)stride.s1 + (long)(kh * dil.s1) - (long)pad.s1;
                if (h < 0 || h >= (long)in.s1) continue;
                for (ulong kw = 0; kw < ker.s2; ++kw) {
                    const long c = ow * (long)stride.s2 + (long)(kw * dil.s2) - (long)pad.s2;
                    if (c < 0 || c >= (long)in.s2) continue;
                    sum += wk[(kd * ker.s1 + kh) * ker.s2 + kw] * src[(d * in.s1 + h) * in.s2 + c];
                }
            }
        }
    }
    y[i] = sum;
}

// The output position that reads input `at` through kernel cell `k`, or -1.
long source(long at, ulong pad, ulong k, ulong dil, ulong stride, ulong count) {
    const long p = at + (long)pad - (long)(k * dil);
    if (p < 0 || p % (long)stride != 0 || p / (long)stride >= (long)count) return -1;
    return p / (long)stride;
}

__kernel void conv_grad_x(__global const T* w, __global const T* gy, __global T* gx, GEOMETRY) {
    const ulong i = get_global_id(0), ov = VOL(outs), iv = VOL(in), kv = VOL(ker);
    const ulong a = i % iv, ci = (i / iv) % ch.s0, n = i / (iv * ch.s0), g = ci / ch.s2, cg = ci % ch.s2;
    const long id = a / (in.s1 * in.s2), ih = (a / in.s2) % in.s1, iw = a % in.s2;
    T sum = 0;
    for (ulong co = g * ch.s3; co < (g + 1) * ch.s3; ++co) {
        __global const T* dy = gy + (n * ch.s1 + co) * ov;
        __global const T* wk = w + (co * ch.s2 + cg) * kv;
        for (ulong kd = 0; kd < ker.s0; ++kd) {
            const long d = source(id, pad.s0, kd, dil.s0, stride.s0, outs.s0);
            if (d < 0) continue;
            for (ulong kh = 0; kh < ker.s1; ++kh) {
                const long h = source(ih, pad.s1, kh, dil.s1, stride.s1, outs.s1);
                if (h < 0) continue;
                for (ulong kw = 0; kw < ker.s2; ++kw) {
                    const long c = source(iw, pad.s2, kw, dil.s2, stride.s2, outs.s2);
                    if (c < 0) continue;
                    sum += wk[(kd * ker.s1 + kh) * ker.s2 + kw] * dy[(d * outs.s1 + h) * outs.s2 + c];
                }
            }
        }
    }
    gx[i] = sum;
}

__kernel void conv_grad_w(__global const T* x, __global const T* gy, __global T* gw, const ulong batch, GEOMETRY) {
    const ulong i = get_global_id(0), ov = VOL(outs), iv = VOL(in), kv = VOL(ker);
    const ulong k = i % kv, cg = (i / kv) % ch.s2, co = i / (kv * ch.s2), g = co / ch.s3;
    const long kd = k / (ker.s1 * ker.s2), kh = (k / ker.s2) % ker.s1, kw = k % ker.s2;
    T sum = 0;
    for (ulong n = 0; n < batch; ++n) {
        __global const T* src = x + (n * ch.s0 + g * ch.s2 + cg) * iv;
        __global const T* dy = gy + (n * ch.s1 + co) * ov;
        for (ulong od = 0; od < outs.s0; ++od) {
            const long d = (long)(od * stride.s0) + kd * (long)dil.s0 - (long)pad.s0;
            if (d < 0 || d >= (long)in.s0) continue;
            for (ulong oh = 0; oh < outs.s1; ++oh) {
                const long h = (long)(oh * stride.s1) + kh * (long)dil.s1 - (long)pad.s1;
                if (h < 0 || h >= (long)in.s1) continue;
                for (ulong ow = 0; ow < outs.s2; ++ow) {
                    const long c = (long)(ow * stride.s2) + kw * (long)dil.s2 - (long)pad.s2;
                    if (c < 0 || c >= (long)in.s2) continue;
                    sum += dy[(od * outs.s1 + oh) * outs.s2 + ow] * src[(d * in.s1 + h) * in.s2 + c];
                }
            }
        }
    }
    gw[i] = sum;
}
