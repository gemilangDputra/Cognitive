#pragma once

#include <cmath>

#include <cognitive/tensor/declaration.hpp>

/**
 * @file range_factories.hpp
 * @brief arange and linspace.
 */

namespace cognitive {
    /// `0, 1, ..., stop-1`.
    template<typename T>
    tensor<T> tensor<T>::arange(T stop) requires properties::number_like<T> {
        return arange(T{0}, stop, T{1});
    }

    /// `start, start+step, ...` while `< stop` (`> stop` for a negative step).
    template<typename T>
    tensor<T> tensor<T>::arange(T start, T stop, T step) requires properties::number_like<T> {
        if (step == T{0}) log::raise<log::code::arange_step_zero>("arange()");

        const auto a = static_cast<long double>(start);
        const auto s = static_cast<long double>(step);
        const long double count_f = std::ceil((static_cast<long double>(stop) - a) / s);
        const std::size_t count = count_f > 0 ? static_cast<std::size_t>(count_f) : 0;

        tensor result = empty({count});
        if (count == 0) return result;
        auto access = result.request_write();
        T* out = access.data();
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = static_cast<T>(a + static_cast<long double>(i) * s);
        }
        return result;
    }

    /// `num` evenly spaced values from `start` to `stop` (included unless `endpoint` is false).
    template<typename T>
    tensor<T> tensor<T>::linspace(T start, T stop, std::size_t num, bool endpoint)
        requires properties::number_like<T>
    {
        if constexpr (!properties::keeps_fraction<T>) log::warn<log::code::linspace_truncates>("linspace()");

        tensor result = empty({num});
        if (num == 0) return result;

        const auto a = static_cast<long double>(start);
        const std::size_t gaps = endpoint ? num - 1 : num;
        const long double step = gaps == 0 ? 0.0L : (static_cast<long double>(stop) - a) / static_cast<long double>(gaps);

        auto access = result.request_write();
        T* out = access.data();
        for (std::size_t i = 0; i < num; ++i) out[i] = static_cast<T>(a + static_cast<long double>(i) * step);
        if (endpoint && num > 1) out[num - 1] = stop;   // exact end value
        return result;
    }

    // ---- gradient-tracking variants ----------------------------------------
    template<typename T>
    tensor<T> tensor<T>::arange(T stop, autograd::requires_grad_t) requires properties::number_like<T> {
        tensor result = arange(stop);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::arange(T start, T stop, autograd::requires_grad_t) requires properties::number_like<T> {
        tensor result = arange(start, stop, T{1});
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::arange(T start, T stop, T step, autograd::requires_grad_t)
        requires properties::number_like<T>
    {
        tensor result = arange(start, stop, step);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::linspace(T start, T stop, std::size_t num, autograd::requires_grad_t)
        requires properties::number_like<T>
    {
        tensor result = linspace(start, stop, num, true);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::linspace(T start, T stop, std::size_t num, bool endpoint, autograd::requires_grad_t)
        requires properties::number_like<T>
    {
        tensor result = linspace(start, stop, num, endpoint);
        result.init_leaf_grad();
        return result;
    }
}
