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
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>   // detail::mean_over
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    namespace detail {
        template<class T>
        void check_channel_vector(const tensor<T>& t, std::size_t channels, const char* name) {
            if (t.shape() != shape_t{channels}) {
                log::raise<log::code::norm_parameter>("batch_norm()", name, shape_text(shape_t{channels}), shape_text(t.shape()));
            }
        }

        template<class T>
        tensor<T> batch_norm_impl(const tensor<T>& x, tensor<T>& running_mean, tensor<T>& running_var,
                                  const tensor<T>* weight, const tensor<T>* bias, bool training, double momentum,
                                  double eps, std::ptrdiff_t channel_dim) {
            if (x.ndim() < 2) log::raise<log::code::batch_norm_rank>("batch_norm()", x.ndim());
            if (!(eps >= 0.0)) log::raise<log::code::norm_eps>("batch_norm()", eps);
            if (!(momentum >= 0.0 && momentum <= 1.0)) log::raise<log::code::norm_momentum>("batch_norm()", momentum);

            const std::size_t cd = shape::normalize_dim(channel_dim, x.ndim(), "batch_norm()");
            const std::size_t channels = x.shape()[cd];
            check_channel_vector(running_mean, channels, "running_mean");
            check_channel_vector(running_var, channels, "running_var");
            if (weight) check_channel_vector(*weight, channels, "weight");
            if (bias) check_channel_vector(*bias, channels, "bias");

            // {1, C, 1, ...}: a per-channel vector laid against x.
            std::vector<std::ptrdiff_t> per_channel(x.ndim(), 1);
            per_channel[cd] = static_cast<std::ptrdiff_t>(channels);
            std::vector<std::size_t> reduced;
            for (std::size_t d = 0; d < x.ndim(); ++d) {
                if (d != cd) reduced.push_back(d);
            }

            tensor<T> y = x;
            if (training) {
                const std::size_t count = channels == 0 ? 0 : x.size() / channels;
                if (count <= 1) log::raise<log::code::batch_norm_batch>("batch_norm()", count);

                const tensor<T> mean = mean_over(x, reduced);
                const tensor<T> centered = x - mean;
                const tensor<T> var = mean_over(centered * centered, reduced);
                y = centered * (var + static_cast<T>(eps)).rsqrt();

                // The running statistics follow the batch, outside the graph.
                const autograd::no_grad_guard no_grad;
                const T m = static_cast<T>(momentum);
                const T unbias = static_cast<T>(static_cast<double>(count) / static_cast<double>(count - 1));
                const tensor<T> batch_mean = mean.detach().reshape(std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(channels)});
                const tensor<T> batch_var = var.detach().reshape(std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(channels)});
                running_mean *= static_cast<T>(T{1} - m);
                running_mean += batch_mean * m;
                running_var *= static_cast<T>(T{1} - m);
                running_var += batch_var * (m * unbias);
            } else {
                const tensor<T> mean = running_mean.reshape(per_channel);
                const tensor<T> var = running_var.reshape(per_channel);
                y = (x - mean) * (var + static_cast<T>(eps)).rsqrt();
            }

            if (weight) y = y * weight->reshape(per_channel);
            if (bias) y = y + bias->reshape(per_channel);
            return y;
        }
    }

    /// Batch normalization with a per-channel scale and shift. See the file comment.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> batch_norm(const tensor<T>& x, tensor<T>& running_mean, tensor<T>& running_var, const tensor<T>& weight,
                         const tensor<T>& bias, bool training, double momentum = 0.1, double eps = 1e-5,
                         std::ptrdiff_t channel_dim = 1) {
        return detail::batch_norm_impl<T>(x, running_mean, running_var, &weight, &bias, training, momentum, eps, channel_dim);
    }

    /// Batch normalization without scale and shift.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> batch_norm(const tensor<T>& x, tensor<T>& running_mean, tensor<T>& running_var, bool training,
                         double momentum = 0.1, double eps = 1e-5, std::ptrdiff_t channel_dim = 1) {
        return detail::batch_norm_impl<T>(x, running_mean, running_var, nullptr, nullptr, training, momentum, eps, channel_dim);
    }
}
