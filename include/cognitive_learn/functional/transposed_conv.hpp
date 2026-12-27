#pragma once

/**
 * @file functional/transposed_conv.hpp
 * @brief `transposed_conv*` and `pointwise_conv*` as plain functions.
 *
 *     auto y = F::transposed_conv2d(x, w, bias, 2, 1, 1);    // stride, padding, output_padding
 *     auto y = F::pointwise_conv2d(x, w, bias);              // 1x1 convolution, w {C_out, C_in}
 *
 * Shapes are in functional/conv_transpose.hpp. A bias is optional in every form.
 */

#include <cstddef>
#include <vector>

#include <cognitive_learn/functional/conv_transpose.hpp>
#include <cognitive_learn/functional/conv.hpp>
#include <cognitive_learn/kernel/impl/transposed_conv.hpp>
#include <cognitive_learn/kernel/opencl/conv.hpp>

namespace cognitive::learn::functional {

    namespace detail {
        /// The kernel of the tensor's device.
        template<std::size_t D, backend::selector B, class T, device::kind V>
        tensor<T, V> transpose_on(const tensor<T, V>& x, const tensor<T, V>& w, const tensor<T, V>* bias,
                                  const cognitive::conv_transpose_options<D>& options, const char* where) {
#if COGNITIVE_HAS_OPENCL
            if constexpr (V != device::kind::cpu) {
                return cognitive::learn::cl_ops::conv_transpose_nd<D, B>(x, w, bias, options, where);
            } else
#endif
            {
                return cognitive::detail::conv_transpose_nd<D, B>(x, w, bias, options, where);
            }
        }
    }

#define COGNITIVE_LEARN_TRANSPOSED(D)                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> transposed_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w, const tensor<T, V>& bias,                 \
                                    const cognitive::conv_transpose_options<D>& options) {                         \
        return detail::transpose_on<D, B>(x, w, &bias, options, "transposed_conv" #D "d()");       \
    }                                                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> transposed_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w,                                        \
                                    const cognitive::conv_transpose_options<D>& options) {                         \
        return detail::transpose_on<D, B>(x, w, static_cast<const tensor<T, V>*>(nullptr), options,   \
                                                          "transposed_conv" #D "d()");                             \
    }                                                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> transposed_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w, const tensor<T, V>& bias,                 \
                                    std::size_t stride = 1, std::size_t padding = 0, std::size_t output_padding = 0, \
                                    std::size_t dilation = 1, std::size_t groups = 1) {                            \
        return transposed_conv##D##d<B>(x, w, bias,                                                                \
            detail::uniform_transpose_options<D>(stride, padding, output_padding, dilation, groups));              \
    }                                                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> transposed_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w, std::size_t stride = 1,                \
                                    std::size_t padding = 0, std::size_t output_padding = 0,                       \
                                    std::size_t dilation = 1, std::size_t groups = 1) {                            \
        return transposed_conv##D##d<B>(x, w,                                                                      \
            detail::uniform_transpose_options<D>(stride, padding, output_padding, dilation, groups));              \
    }                                                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> pointwise_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w, const tensor<T, V>& bias) {                \
        return cognitive::conv##D##d<B>(x, detail::pointwise_weight<D>(w), bias, cognitive::conv_options<D>{});    \
    }                                                                                                              \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                                 \
    tensor<T, V> pointwise_conv##D##d(const tensor<T, V>& x, const tensor<T, V>& w) {                                       \
        return cognitive::conv##D##d<B>(x, detail::pointwise_weight<D>(w), cognitive::conv_options<D>{});          \
    }
    COGNITIVE_LEARN_TRANSPOSED(1)
    COGNITIVE_LEARN_TRANSPOSED(2)
    COGNITIVE_LEARN_TRANSPOSED(3)
#undef COGNITIVE_LEARN_TRANSPOSED
}
