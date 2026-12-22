#pragma once

/**
 * @file functional/conv.hpp
 * @brief `functional::conv1d`, `conv2d` and `conv3d`: convolution as a plain function.
 *
 *     namespace F = cognitive::learn::functional;
 *     auto y = F::conv2d(x, w);                          // x {N, C, H, W}, w {O, C, KH, KW}
 *     auto y = F::conv2d(x, w, bias);                    // bias {O}
 *     auto y = F::conv2d(x, w, bias, 2, 1);              // stride 2, padding 1, the same in every dimension
 *     auto y = F::conv2d(x, w, bias, 1, 2, 2, 4);        // stride, padding, dilation, groups
 *     auto y = F::conv2d(x, w, bias, {.stride = {2, 1}, .padding = {1, 0}});   // one value per dimension
 *     auto y = F::conv2d<backend::native>(x, w, bias);   // a named backend (strict)
 *
 * The weight and the bias are arguments and the caller owns them: no layer object, no hidden state. The layers
 * `nn::conv1d`, `nn::conv2d` and `nn::conv3d` are the stateful form: they own a weight and a bias and call these
 * functions. Use the functions for a one-off computation, for a weight you manage yourself (a fixed filter bank,
 * weights shared between two calls), or inside your own layer.
 *
 * What the functions do is what the core ops (ops/conv.hpp) do: shapes and the meaning of the options are in
 * ops/conv_plan.hpp, "convolution" is cross-correlation, an input without a batch dimension gives an output
 * without one, and autograd gives the gradients of the input, the weight and the bias (the backward pass is not
 * differentiable). The backend selector is the same one: `backend::automatic` by default (oneDNN, then BLAS, then
 * native, whichever is compiled in, enabled and big enough), and a named backend is strict.
 *
 * Three forms of the arguments, for each of the three functions:
 *  - plain numbers: `stride`, `padding` and `dilation` are one number used in every spatial dimension, then `groups`;
 *  - an options struct: `conv_options<D>` (`conv1d_options`, `conv2d_options`, `conv3d_options`), for a different
 *    value per dimension;
 *  - each of the two with or without a bias.
 *
 * Errors are the core ones (codes 420–426): wrong input rank, wrong weight shape, invalid `groups`, channel
 * mismatch, stride or dilation below 1, wrong bias shape, and a padded input smaller than the dilated kernel.
 */

#include <cstddef>

#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/conv.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    namespace detail {
        /// The options that say "this number in every spatial dimension".
        template<std::size_t D>
        cognitive::conv_options<D> uniform_conv_options(std::size_t stride, std::size_t padding, std::size_t dilation,
                                                        std::size_t groups) {
            cognitive::conv_options<D> opt;
            opt.stride = cognitive::conv_options<D>::filled(stride);
            opt.padding = cognitive::conv_options<D>::filled(padding);
            opt.dilation = cognitive::conv_options<D>::filled(dilation);
            opt.groups = groups;
            return opt;
        }
    }

// One family per dimensionality: with / without bias, plain numbers or an options struct.
#define COGNITIVE_LEARN_CONV_FAMILY(NAME, D)                                                                         \
    /** `NAME` with a bias and an options struct. */                                                                 \
    template<backend::selector B = backend::automatic, typename T>                                                   \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& weight, const tensor<T>& bias,                               \
                   const cognitive::conv_options<D>& options) {                                                      \
        return cognitive::NAME<B>(x, weight, bias, options);                                                         \
    }                                                                                                                \
    /** `NAME` without a bias, with an options struct. */                                                            \
    template<backend::selector B = backend::automatic, typename T>                                                   \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& weight, const cognitive::conv_options<D>& options) {        \
        return cognitive::NAME<B>(x, weight, options);                                                               \
    }                                                                                                                \
    /** `NAME` with a bias; `stride`, `padding` and `dilation` are one number for every spatial dimension. */        \
    template<backend::selector B = backend::automatic, typename T>                                                   \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& weight, const tensor<T>& bias, std::size_t stride = 1,       \
                   std::size_t padding = 0, std::size_t dilation = 1, std::size_t groups = 1) {                      \
        return cognitive::NAME<B>(x, weight, bias, detail::uniform_conv_options<D>(stride, padding, dilation, groups)); \
    }                                                                                                                \
    /** `NAME` without a bias; `stride`, `padding` and `dilation` are one number for every spatial dimension. */     \
    template<backend::selector B = backend::automatic, typename T>                                                   \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& weight, std::size_t stride = 1, std::size_t padding = 0,     \
                   std::size_t dilation = 1, std::size_t groups = 1) {                                               \
        return cognitive::NAME<B>(x, weight, detail::uniform_conv_options<D>(stride, padding, dilation, groups));    \
    }

    /// One-dimensional convolution: x {N, C, L} or {C, L}, weight {O, C / groups, K}, bias {O}.
    COGNITIVE_LEARN_CONV_FAMILY(conv1d, 1)
    /// Two-dimensional convolution: x {N, C, H, W} or {C, H, W}, weight {O, C / groups, KH, KW}, bias {O}.
    COGNITIVE_LEARN_CONV_FAMILY(conv2d, 2)
    /// Three-dimensional convolution: x {N, C, D, H, W} or {C, D, H, W}, weight {O, C / groups, KD, KH, KW}, bias {O}.
    COGNITIVE_LEARN_CONV_FAMILY(conv3d, 3)

#undef COGNITIVE_LEARN_CONV_FAMILY
}
