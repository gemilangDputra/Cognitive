#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file conv_transpose.hpp
 * @brief `transposed_conv{1,2,3}d`: the adjoint of convolution, with autograd.
 *
 *     input   {N, C_in, *spatial}  or {C_in, *spatial}
 *     weight  {C_in, C_out / groups, *kernel}
 *     bias    {C_out}                                        (optional)
 *     output  {N, C_out, *out}  with  out = (in - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1
 *
 * `output_padding` must be smaller than the stride. The forward pass is the input gradient of a
 * convolution, so it runs on the same kernels and backend selector as `conv2d` (native, BLAS, oneDNN).
 * The gradients are not differentiable themselves.
 */

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

#include <cognitive_learn/functional/convolution.hpp>
#include <cognitive_learn/functional/conv_transpose_plan.hpp>
#include <cognitive_learn/kernel/impl/conv_transpose.hpp>

namespace cognitive {

}
