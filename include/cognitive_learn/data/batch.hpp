#pragma once

/**
 * @file data/batch.hpp
 * @brief `data::make_batch`: stacks samples into one mini-batch.
 *
 *     auto all = data::make_batch(samples);                                  // every sample, columns
 *     auto all = data::make_batch(samples, data::batch_layout::batch_first);
 *     auto part = data::make_batch(samples, order, 0, 8);                    // samples order[0..8)
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/ops/functional.hpp>         // stack
#include <cognitive/tensor/tensor.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>   // empty without OpenCL
#include <cognitive_learn/data/layout.hpp>
#include <cognitive_learn/data/mini_batch.hpp>
#include <cognitive_learn/data/sample.hpp>

#include <cstddef>
#include <numeric>
#include <vector>

namespace cognitive::learn::data {
    /// Stacks the samples `order[begin..end)` into one mini-batch, as columns or along a new first
    /// dimension, depending on `layout`. Every sample must have the shape of the first one.
    /// `where` names the caller in error messages.
    template<class T>
    mini_batch<T> make_batch(const std::vector<sample<T>>& samples, const std::vector<std::size_t>& order,
                             std::size_t begin, std::size_t end, batch_layout layout = batch_layout::columns,
                             const char* where = "data::make_batch()") {
        if (begin >= end || end > order.size()) {
            log::raise<log::code::batch_range>(where, begin, end, order.size());
        }
        for (std::size_t j = begin; j < end; ++j) {
            if (order[j] >= samples.size()) log::raise<log::code::batch_range>(where, begin, end, samples.size());
        }

        const shape_t input_shape = samples[order[begin]].input.shape();
        const shape_t target_shape = samples[order[begin]].target.shape();

        const auto check = [&](std::size_t index, const shape_t& x, const shape_t& y) {
            const sample<T>& s = samples[index];
            if (s.input.shape() != x || s.target.shape() != y) {
                log::raise<log::code::trainer_sample_shape>(where, index, shape_text(s.input.shape()),
                                                            shape_text(s.target.shape()), shape_text(x),
                                                            shape_text(y));
            }
        };

        if (layout == batch_layout::columns) {
            const std::size_t n = end - begin;
            const std::size_t features = input_shape.size() == 2 ? input_shape[0] : 0;
            const std::size_t classes = target_shape.size() == 2 ? target_shape[0] : 0;

            std::vector<T> x(features * n);
            std::vector<T> y(classes * n);
            for (std::size_t j = 0; j < n; ++j) {
                check(order[begin + j], shape_t{features, 1}, shape_t{classes, 1});
                const sample<T>& s = samples[order[begin + j]];
                for (std::size_t f = 0; f < features; ++f) x[f * n + j] = s.input.at({f, 0});
                for (std::size_t c = 0; c < classes; ++c) y[c * n + j] = s.target.at({c, 0});
            }
            return mini_batch<T>{tensor<T>::from_flat(shape_t{features, n}, x),
                                 tensor<T>::from_flat(shape_t{classes, n}, y)};
        }

        std::vector<tensor<T>> inputs;
        std::vector<tensor<T>> targets;
        inputs.reserve(end - begin);
        targets.reserve(end - begin);
        for (std::size_t j = begin; j < end; ++j) {
            check(order[j], input_shape, target_shape);
            inputs.push_back(samples[order[j]].input);
            targets.push_back(samples[order[j]].target);
        }
        return mini_batch<T>{cognitive::stack(inputs, 0), cognitive::stack(targets, 0)};
    }

    /// The same batch on device `D` (the batch itself when it is there already).
    template<device::kind D, class T, device::kind S>
    mini_batch<T, D> to_device(const mini_batch<T, S>& b) {
        if constexpr (D == S) return b;
        else return {b.input.template to<D>(), b.target.template to<D>()};
    }

    /// Stacks all of `samples`, in their order.
    template<class T>
    mini_batch<T> make_batch(const std::vector<sample<T>>& samples, batch_layout layout = batch_layout::columns) {
        std::vector<std::size_t> order(samples.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        return make_batch(samples, order, 0, order.size(), layout);
    }
}
