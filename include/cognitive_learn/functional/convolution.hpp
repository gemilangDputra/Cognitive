#pragma once

#include <cognitive_learn/module.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive_learn/kernel/dispatch/conv_dispatch.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive_learn/kernel/native/conv_native.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/tensor/join.hpp>
#include <cognitive_learn/kernel/impl/convolution.hpp>

/**
 * @file conv.hpp
 * @brief `conv1d`, `conv2d` and `conv3d`: convolution with stride, padding, dilation, groups and autograd.
 *
 *     auto y = cognitive::conv2d(x, w);                          // x {N, C, H, W}, w {O, C, KH, KW}
 *     auto y = cognitive::conv2d(x, w, bias);                    // bias {O}
 *     auto y = cognitive::conv2d(x, w, bias, {.stride = {2, 2}, .padding = {1, 1}});
 *     auto y = cognitive::conv2d(x, w, {.dilation = {2, 2}, .groups = 2});   // options only, no bias
 *     auto y = cognitive::conv1d<backend::onednn>(x, w, bias);   // a named backend (strict)
 *
 * Shapes and the meaning of the options are in conv_plan.hpp. An input without a batch dimension
 * ({C, ...}) gives an output without one.
 *
 * Kernel choice (see kernel/dispatch/conv_dispatch.hpp). `backend::automatic` (the default) uses oneDNN for float and
 * BLAS (im2col + gemm) for float and double when they are compiled in, enabled and the problem is big enough,
 * and otherwise the native kernels, which take any element type with `+` and `*`. A named backend is strict:
 * it reports an error instead of running somewhere else. Eigen and LAPACK have no convolution.
 *
 * Autograd (float and double): the gradients of the input, the weight and the bias are computed by the same
 * backend selector. They are plain tensors: the backward pass itself is not differentiable.
 */

// One family per dimensionality: with / without bias, with / without options, default or named backend.
#define COGNITIVE_CONV_FAMILY(NAME, D)                                                                          \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias, const conv_options<D>& opt) { \
        return detail::conv_nd<D, B>(x, w, &bias, opt, #NAME "()");                                             \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias) {                             \
        return detail::conv_nd<D, B>(x, w, &bias, conv_options<D>{}, #NAME "()");                               \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const conv_options<D>& opt) {                        \
        return detail::conv_nd<D, B>(x, w, static_cast<const tensor<T>*>(nullptr), opt, #NAME "()");                                           \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w) {                                                    \
        return detail::conv_nd<D, B>(x, w, static_cast<const tensor<T>*>(nullptr), conv_options<D>{}, #NAME "()");                             \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias, const conv_options<D>& opt) { \
        return NAME<backend::automatic>(x, w, bias, opt);                                                       \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias) {                             \
        return NAME<backend::automatic>(x, w, bias);                                                            \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const conv_options<D>& opt) {                        \
        return NAME<backend::automatic>(x, w, opt);                                                             \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w) {                                                    \
        return NAME<backend::automatic>(x, w);                                                                  \
    }

namespace cognitive {
    /// One-dimensional convolution: x {N, C, L} or {C, L}, w {O, C / groups, K}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv1d, 1)
    /// Two-dimensional convolution: x {N, C, H, W} or {C, H, W}, w {O, C / groups, KH, KW}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv2d, 2)
    /// Three-dimensional convolution: x {N, C, D, H, W} or {C, D, H, W}, w {O, C / groups, KD, KH, KW}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv3d, 3)
}

#undef COGNITIVE_CONV_FAMILY
