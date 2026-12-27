#pragma once

#include <type_traits>
#include <cstddef>
#include <vector>
#include <cognitive/autograd/mode.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>   // detail::mean_over
#include <cognitive_learn/module.hpp>

/**
 * @file batch_norm.hpp
 * @brief Implementation behind cognitive_learn/functional/batch_norm.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        template<class T, device::kind D = device::kind::cpu>
        void check_channel_vector(const tensor<T, D>& t, std::size_t channels, const char* name) {
            if (t.shape() != shape_t{channels}) {
                log::raise<log::code::norm_parameter>("batch_norm()", name, shape_text(shape_t{channels}), shape_text(t.shape()));
            }
        }

        template<class T, device::kind D = device::kind::cpu>
        tensor<T, D> batch_norm_impl(const tensor<T, D>& x, tensor<T, D>& running_mean, tensor<T, D>& running_var,
                                  const std::type_identity_t<tensor<T, D>>* weight, const std::type_identity_t<tensor<T, D>>* bias, bool training, double momentum,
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

            tensor<T, D> y = x;
            if (training) {
                const std::size_t count = channels == 0 ? 0 : x.size() / channels;
                if (count <= 1) log::raise<log::code::batch_norm_batch>("batch_norm()", count);

                const tensor<T, D> mean = mean_over(x, reduced);
                const tensor<T, D> centered = x - mean;
                const tensor<T, D> var = mean_over(centered * centered, reduced);
                y = centered * (var + static_cast<T>(eps)).rsqrt();

                // The running statistics follow the batch, outside the graph.
                const autograd::no_grad_guard no_grad;
                const T m = static_cast<T>(momentum);
                const T unbias = static_cast<T>(static_cast<double>(count) / static_cast<double>(count - 1));
                const tensor<T, D> batch_mean = mean.detach().reshape(std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(channels)});
                const tensor<T, D> batch_var = var.detach().reshape(std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(channels)});
                running_mean *= static_cast<T>(T{1} - m);
                running_mean += batch_mean * m;
                running_var *= static_cast<T>(T{1} - m);
                running_var += batch_var * (m * unbias);
            } else {
                const tensor<T, D> mean = running_mean.reshape(per_channel);
                const tensor<T, D> var = running_var.reshape(per_channel);
                y = (x - mean) * (var + static_cast<T>(eps)).rsqrt();
            }

            if (weight) y = y * weight->reshape(per_channel);
            if (bias) y = y + bias->reshape(per_channel);
            return y;
        }
    }
}
