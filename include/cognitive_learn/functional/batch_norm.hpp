#pragma once

/**
 * @file functional/batch_norm.hpp
 * @brief Batch normalization: every channel is normalized over the batch (and the spatial dimensions).
 *
 *     tensor<float> mean = tensor<float>::zeros({C}), var = tensor<float>::ones({C});    // running statistics
 *     auto y = functional::batch_norm(x, mean, var, gamma, beta, true);    // training: x {N, C, ...}
 *     auto z = functional::batch_norm(x, mean, var, gamma, beta, false);   // evaluation: uses mean, var
 *     auto w = functional::batch_norm(x, mean, var, true, 0.1, 1e-5, 0);   // channels are dimension 0 ({C, N})
 *
 * `channel_dim` (default 1, like {N, C, H, W}) is the dimension that holds the channels; every other
 * dimension is reduced. `x` needs at least 2 dimensions.
 *
 * Training: the statistics are those of this batch (biased variance, used for the output), and the running
 * statistics are updated in place: `running = (1 - momentum) * running + momentum * batch`, where the
 * running variance takes the unbiased batch variance (divided by count - 1). This needs more than one value
 * per channel. Evaluation: `running_mean` and `running_var` are used and not changed.
 *
 * `weight` and `bias` ({C}) scale and shift each channel; the overloads without them do neither.
 * Element type: a fractional number. Gradient: through x, weight and bias (the running statistics get none).
 */

#include <cstddef>
#include <vector>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>   // detail::mean_over
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/batch_norm.hpp>

namespace cognitive::learn::functional {

    /// Batch normalization with a per-channel scale and shift. See the file comment.
    template<typename T, device::kind D = device::kind::cpu> requires properties::can_float_math<T>
    tensor<T, D> batch_norm(const tensor<T, D>& x, tensor<T, D>& running_mean, tensor<T, D>& running_var, const tensor<T, D>& weight,
                         const tensor<T, D>& bias, bool training, double momentum = 0.1, double eps = 1e-5,
                         std::ptrdiff_t channel_dim = 1) {
        return detail::batch_norm_impl<T>(x, running_mean, running_var, &weight, &bias, training, momentum, eps, channel_dim);
    }

    /// Batch normalization without scale and shift.
    template<typename T, device::kind D = device::kind::cpu> requires properties::can_float_math<T>
    tensor<T, D> batch_norm(const tensor<T, D>& x, tensor<T, D>& running_mean, tensor<T, D>& running_var, bool training,
                         double momentum = 0.1, double eps = 1e-5, std::ptrdiff_t channel_dim = 1) {
        return detail::batch_norm_impl<T>(x, running_mean, running_var, nullptr, nullptr, training, momentum, eps, channel_dim);
    }
}
