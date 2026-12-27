#pragma once

/**
 * @file ops/opencl.hpp
 * @brief Free functions of the OpenCL tensor, and the errors for mixed devices.
 *
 * The same names as for CPU tensors. A backend argument (`add<backend::onednn>`) is accepted and ignored.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive/backend/tags.hpp>

namespace cognitive {
#define COGNITIVE_CL_FREE_BINARY(NAME, EXPR)                                                        \
    template<backend::selector B = backend::automatic, typename T>                                  \
    tensor<T, device::kind::opencl> NAME(const tensor<T, device::kind::opencl>& a,                  \
                                         const tensor<T, device::kind::opencl>& b) {                \
        return EXPR;                                                                                \
    }

    COGNITIVE_CL_FREE_BINARY(add, a + b)
    COGNITIVE_CL_FREE_BINARY(subtract, a - b)
    COGNITIVE_CL_FREE_BINARY(multiply, a * b)
    COGNITIVE_CL_FREE_BINARY(divide, a / b)
    COGNITIVE_CL_FREE_BINARY(matmul, a.matmul(b))
    COGNITIVE_CL_FREE_BINARY(dot, a.dot(b))
    COGNITIVE_CL_FREE_BINARY(maximum, a.maximum(b))
    COGNITIVE_CL_FREE_BINARY(minimum, a.minimum(b))
    COGNITIVE_CL_FREE_BINARY(pow, a.pow(b))
#undef COGNITIVE_CL_FREE_BINARY

#define COGNITIVE_CL_FREE_UNARY(NAME, MEMBER)                                                       \
    template<backend::selector B = backend::automatic, typename T>                                  \
    tensor<T, device::kind::opencl> NAME(const tensor<T, device::kind::opencl>& a) { return a.MEMBER(); }

    COGNITIVE_CL_FREE_UNARY(abs, abs)
    COGNITIVE_CL_FREE_UNARY(sign, sign)
    COGNITIVE_CL_FREE_UNARY(square, square)
    COGNITIVE_CL_FREE_UNARY(sqrt, sqrt)
    COGNITIVE_CL_FREE_UNARY(exp, exp)
    COGNITIVE_CL_FREE_UNARY(floor, floor)
    COGNITIVE_CL_FREE_UNARY(ceil, ceil)
    COGNITIVE_CL_FREE_UNARY(trunc, trunc)
    COGNITIVE_CL_FREE_UNARY(round, round)
    COGNITIVE_CL_FREE_UNARY(sin, sin)
    COGNITIVE_CL_FREE_UNARY(cos, cos)
    COGNITIVE_CL_FREE_UNARY(tan, tan)
    COGNITIVE_CL_FREE_UNARY(asin, asin)
    COGNITIVE_CL_FREE_UNARY(acos, acos)
    COGNITIVE_CL_FREE_UNARY(atan, atan)
    COGNITIVE_CL_FREE_UNARY(sinh, sinh)
    COGNITIVE_CL_FREE_UNARY(cosh, cosh)
    COGNITIVE_CL_FREE_UNARY(tanh, tanh)
    COGNITIVE_CL_FREE_UNARY(asinh, asinh)
    COGNITIVE_CL_FREE_UNARY(acosh, acosh)
    COGNITIVE_CL_FREE_UNARY(atanh, atanh)
    COGNITIVE_CL_FREE_UNARY(cbrt, cbrt)
    COGNITIVE_CL_FREE_UNARY(rsqrt, rsqrt)
    COGNITIVE_CL_FREE_UNARY(reciprocal, reciprocal)
    COGNITIVE_CL_FREE_UNARY(log2, log2)
    COGNITIVE_CL_FREE_UNARY(log10, log10)
    COGNITIVE_CL_FREE_UNARY(exp2, exp2)
    COGNITIVE_CL_FREE_UNARY(ln, log)
#undef COGNITIVE_CL_FREE_UNARY

    template<typename T>
    tensor<T, device::kind::opencl> sum(const tensor<T, device::kind::opencl>& t) { return t.sum(); }
    template<typename T>
    tensor<T, device::kind::opencl> sum(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim,
                                        bool keepdim = false) {
        return t.sum(dim, keepdim);
    }
    template<typename T>
    tensor<T, device::kind::opencl> mean(const tensor<T, device::kind::opencl>& t) { return t.mean(); }
    template<typename T>
    tensor<T, device::kind::opencl> mean(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim,
                                        bool keepdim = false) {
        return t.mean(dim, keepdim);
    }
    template<typename T>
    tensor<T, device::kind::opencl> max(const tensor<T, device::kind::opencl>& t) { return t.max(); }
    template<typename T>
    tensor<T, device::kind::opencl> max(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim,
                                        bool keepdim = false) {
        return t.max(dim, keepdim);
    }
    template<typename T>
    tensor<T, device::kind::opencl> min(const tensor<T, device::kind::opencl>& t) { return t.min(); }
    template<typename T>
    tensor<T, device::kind::opencl> min(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim,
                                        bool keepdim = false) {
        return t.min(dim, keepdim);
    }

    template<typename T>
    tensor<T, device::kind::opencl> copy(const tensor<T, device::kind::opencl>& t) { return t.copy(); }
    template<typename T>
    tensor<T, device::kind::opencl> detach(const tensor<T, device::kind::opencl>& t) { return t.detach(); }

    // ---- with a number ------------------------------------------------------
#define COGNITIVE_CL_FREE_SCALAR(NAME)                                                              \
    template<backend::selector B = backend::automatic, typename T, typename S>                      \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                         \
    tensor<T, device::kind::opencl> NAME(const tensor<T, device::kind::opencl>& a, const S& s) {    \
        return a.NAME(s);                                                                           \
    }                                                                                               \
    template<backend::selector B = backend::automatic, typename T, typename S>                      \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                         \
    tensor<T, device::kind::opencl> NAME(const S& s, const tensor<T, device::kind::opencl>& a) {    \
        return tensor<T, device::kind::opencl>::scalar_first_##NAME(detail::scalar_to<T>(s, #NAME "()"), a);  \
    }
    COGNITIVE_CL_FREE_SCALAR(maximum)
    COGNITIVE_CL_FREE_SCALAR(minimum)
    COGNITIVE_CL_FREE_SCALAR(pow)
#undef COGNITIVE_CL_FREE_SCALAR

    // ---- argmax, norms, logic -----------------------------------------------
    template<typename T>
    auto argmax(const tensor<T, device::kind::opencl>& t) { return t.argmax(); }
    template<typename T>
    auto argmax(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim, bool keepdim = false) {
        return t.argmax(dim, keepdim);
    }
    template<typename T>
    auto argmin(const tensor<T, device::kind::opencl>& t) { return t.argmin(); }
    template<typename T>
    auto argmin(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim, bool keepdim = false) {
        return t.argmin(dim, keepdim);
    }
    template<typename T>
    auto norm(const tensor<T, device::kind::opencl>& t, double p = 2.0) { return t.norm(p); }
    template<typename T>
    auto norm(const tensor<T, device::kind::opencl>& t, double p, std::ptrdiff_t dim, bool keepdim = false) {
        return t.norm(p, dim, keepdim);
    }
    template<typename T>
    auto length(const tensor<T, device::kind::opencl>& t) { return t.length(); }
    template<typename T>
    auto length(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim, bool keepdim = false) {
        return t.length(dim, keepdim);
    }
    template<typename T>
    auto distance(const tensor<T, device::kind::opencl>& a, const tensor<T, device::kind::opencl>& b,
                  double p = 2.0) {
        return a.distance(b, p);
    }
    template<typename T>
    auto distance(const tensor<T, device::kind::opencl>& a, const tensor<T, device::kind::opencl>& b, double p,
                  std::ptrdiff_t dim, bool keepdim = false) {
        return a.distance(b, p, dim, keepdim);
    }
    template<typename T>
    bool all(const tensor<T, device::kind::opencl>& t) { return t.all(); }
    template<typename T>
    bool any(const tensor<T, device::kind::opencl>& t) { return t.any(); }
    template<typename T>
    auto all(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim, bool keepdim = false) {
        return t.all(dim, keepdim);
    }
    template<typename T>
    auto any(const tensor<T, device::kind::opencl>& t, std::ptrdiff_t dim, bool keepdim = false) {
        return t.any(dim, keepdim);
    }

    // ---- cat, stack, diag -----------------------------------------------------
#define COGNITIVE_CL_FREE_JOIN(NAME, STACKING)                                                      \
    template<typename T>                                                                            \
    tensor<T, device::kind::opencl> NAME(std::span<const tensor<T, device::kind::opencl>> parts,    \
                                         std::ptrdiff_t dim = 0) {                                  \
        return tensor<T, device::kind::opencl>::join(parts, dim, STACKING, #NAME "()");             \
    }                                                                                               \
    template<typename T>                                                                            \
    tensor<T, device::kind::opencl> NAME(const std::vector<tensor<T, device::kind::opencl>>& parts, \
                                         std::ptrdiff_t dim = 0) {                                  \
        return tensor<T, device::kind::opencl>::join(parts, dim, STACKING, #NAME "()");             \
    }                                                                                               \
    template<typename T>                                                                            \
    tensor<T, device::kind::opencl> NAME(std::initializer_list<tensor<T, device::kind::opencl>> parts, \
                                         std::ptrdiff_t dim = 0) {                                  \
        return tensor<T, device::kind::opencl>::join({parts.begin(), parts.size()}, dim, STACKING,  \
                                                     #NAME "()");                                   \
    }
    COGNITIVE_CL_FREE_JOIN(cat, false)
    COGNITIVE_CL_FREE_JOIN(stack, true)
#undef COGNITIVE_CL_FREE_JOIN

    template<typename T>
    tensor<T, device::kind::opencl> diag(const tensor<T, device::kind::opencl>& v, std::ptrdiff_t k = 0) {
        return tensor<T, device::kind::opencl>::diag(v, k);
    }

    // ---- operands on different devices: a compile error ----------------------
#define COGNITIVE_DEVICE_MISMATCH(NAME, QUALIFIER)                                                  \
    template<class A, device::kind DA, class B, device::kind DB>                                    \
        requires (DA != DB)                                                                         \
    auto NAME(QUALIFIER tensor<A, DA>& a, const tensor<B, DB>&) {                                   \
        static_assert(DA == DB, "cognitive: operands are on different devices");                    \
        return a;                                                                                   \
    }

    COGNITIVE_DEVICE_MISMATCH(operator+, const)
    COGNITIVE_DEVICE_MISMATCH(operator-, const)
    COGNITIVE_DEVICE_MISMATCH(operator*, const)
    COGNITIVE_DEVICE_MISMATCH(operator/, const)
    COGNITIVE_DEVICE_MISMATCH(add, const)
    COGNITIVE_DEVICE_MISMATCH(subtract, const)
    COGNITIVE_DEVICE_MISMATCH(multiply, const)
    COGNITIVE_DEVICE_MISMATCH(divide, const)
    COGNITIVE_DEVICE_MISMATCH(matmul, const)
    COGNITIVE_DEVICE_MISMATCH(dot, const)
    COGNITIVE_DEVICE_MISMATCH(maximum, const)
    COGNITIVE_DEVICE_MISMATCH(minimum, const)
    COGNITIVE_DEVICE_MISMATCH(pow, const)
    COGNITIVE_DEVICE_MISMATCH(operator+=, )
    COGNITIVE_DEVICE_MISMATCH(operator-=, )
    COGNITIVE_DEVICE_MISMATCH(operator*=, )
    COGNITIVE_DEVICE_MISMATCH(operator/=, )
#undef COGNITIVE_DEVICE_MISMATCH
}
#endif
