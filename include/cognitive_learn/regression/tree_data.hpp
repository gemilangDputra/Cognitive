#pragma once

/**
 * @file regression/tree_data.hpp
 * @brief Host copies and input checks shared by the models that work on the host.
 */

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive/geometry/text.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::regression::detail {
    /// Training or inference data on the host, `x` row-major.
    template<class T>
    struct table {
        std::size_t rows = 0;
        std::size_t features = 0;
        std::vector<T> x;
        std::vector<T> y;
    };

    /// Checks the shape and values of `x` and copies it to the host.
    template<class T, device::kind D>
    table<T> read_inputs(const tensor<T, D>& x, std::string_view where) {
        if (x.ndim() != 2) {
            log::raise<log::code::regressor_input_rank>(where, x.ndim(), shape_text(x.shape()));
        }
        table<T> data;
        data.rows = x.shape()[0];
        data.features = x.shape()[1];
        data.x.reserve(data.rows * data.features);

        // One transfer for device tensors, instead of one per element.
        const auto read = [&](const auto& host) {
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (std::size_t j = 0; j < data.features; ++j) {
                    const T value = host.at({i, j});
                    if (!std::isfinite(value)) log::raise<log::code::regressor_non_finite>(where, "x");
                    data.x.push_back(value);
                }
            }
        };
        if constexpr (D == device::kind::cpu) read(x);
        else read(x.to_host());
        return data;
    }

    /// `read_inputs` for `predict`: the feature count must match the training data.
    template<class T, device::kind D>
    table<T> read_query(const tensor<T, D>& x, std::size_t features, std::string_view where) {
        table<T> data = read_inputs(x, where);
        if (data.features != features) {
            log::raise<log::code::regressor_features>(where, features, data.features);
        }
        return data;
    }

    /// `read_inputs` plus the targets, shape (samples) or (samples, 1).
    template<class T, device::kind D>
    table<T> read_training(const tensor<T, D>& x, const tensor<T, D>& y, std::string_view where) {
        table<T> data = read_inputs(x, where);
        if (!(y.ndim() == 1 || (y.ndim() == 2 && y.shape()[1] == 1))) {
            log::raise<log::code::regressor_target_shape>(where, shape_text(y.shape()));
        }
        if (y.shape()[0] != data.rows) {
            log::raise<log::code::regressor_samples>(where, data.rows, y.shape()[0]);
        }
        if (data.rows == 0) log::raise<log::code::trainer_no_samples>(where);

        const auto read = [&](const auto& host) {
            data.y.reserve(data.rows);
            for (std::size_t i = 0; i < data.rows; ++i) {
                const T value = host.ndim() == 1 ? host.at({i}) : host.at({i, 0});
                if (!std::isfinite(value)) log::raise<log::code::regressor_non_finite>(where, "y");
                data.y.push_back(value);
            }
        };
        if constexpr (D == device::kind::cpu) read(y);
        else read(y.to_host());
        return data;
    }
}
