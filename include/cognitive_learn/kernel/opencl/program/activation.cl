// Element-wise activations in one pass each. Options: -DT=float|double, plus -DCOGNITIVE_FP64 for double.
// The inputs are packed row-major runs that start at their offset; `out` starts at 0.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define C(v) v
#else
#define C(v) v##f
#endif

#define UNARY(name, expr)                                                                   \
    __kernel void name(__global const T* in, const ulong in_at, __global T* out) {          \
        const size_t i = get_global_id(0);                                                  \
        const T x = in[in_at + i];                                                          \
        out[i] = (expr);                                                                    \
    }

// `s` is what the slope reads: the input or the output of the forward pass.
#define BACKWARD(name, slope)                                                               \
    __kernel void name(__global const T* g, const ulong g_at, __global const T* saved,      \
                       const ulong s_at, __global T* out) {                                 \
        const size_t i = get_global_id(0);                                                  \
        const T s = saved[s_at + i];                                                        \
        out[i] = g[g_at + i] * (slope);                                                     \
    }

inline T logistic(const T x) {
    const T e = exp(-fabs(x));                  // never overflows; NaN stays NaN
    return (x < C(0.0) ? e : C(1.0)) / (C(1.0) + e);
}

inline T normal_cdf(const T x) { return C(0.5) * (C(1.0) + erf(x * C(0.70710678118654752440))); }
inline T normal_pdf(const T x) { return C(0.39894228040143267794) * exp(C(-0.5) * x * x); }

UNARY(sigmoid_forward, logistic(x))
UNARY(softplus_forward, (x < C(0.0) ? C(0.0) : x) + log1p(exp(-fabs(x))))
UNARY(gelu_forward, C(0.5) * x * (C(1.0) + erf(x * C(0.70710678118654752440))))

BACKWARD(relu_backward, s > C(0.0) ? C(1.0) : C(0.0))                // s = input
BACKWARD(sigmoid_backward, s * (C(1.0) - s))                         // s = output
BACKWARD(tanh_backward, C(1.0) - s * s)                              // s = output
BACKWARD(softplus_backward, logistic(s))                             // s = input
BACKWARD(gelu_backward, normal_cdf(s) + s * normal_pdf(s))           // s = input
