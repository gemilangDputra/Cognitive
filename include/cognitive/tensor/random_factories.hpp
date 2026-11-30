#pragma once

#include <mutex>
#include <random>

#include <cognitive/detail/random.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file random_factories.hpp
 * @brief rand, randn, randint (reproducible with `cognitive::random::seed`).
 */

namespace cognitive {
    template<typename T>
    template<class Distribution>
    void tensor<T>::generate(Distribution distribution) {
        if (size_ == 0) return;
        auto access = data_->request_write();
        T* out = access.data();

        std::lock_guard<std::mutex> lock(random::engine_mutex());
        auto& engine = random::engine();
        for (std::size_t i = 0; i < size_; ++i) out[i] = distribution(engine);
    }

    // The draws are made in `double` / `unsigned long long` and converted to
    // `T`, so any type that behaves like a number works (duck typing), not
    // only the built-in ones.
    template<typename T>
    tensor<T> tensor<T>::rand(shape_t shape) requires properties::fractional_number<T> {
        return rand(std::move(shape), T{0}, T{1});
    }

    template<typename T>
    tensor<T> tensor<T>::rand(shape_t shape, T low, T high) requires properties::fractional_number<T> {
        if (!(low < high)) log::raise<log::code::range_empty>("rand()", static_cast<long double>(low), static_cast<long double>(high));
        tensor result = empty(std::move(shape));
        std::uniform_real_distribution<double> uniform(static_cast<double>(static_cast<long double>(low)),
                                                       static_cast<double>(static_cast<long double>(high)));
        result.generate([&](auto& engine) {
            const T value = static_cast<T>(static_cast<long double>(uniform(engine)));
            return value < high ? value : low;   // rounding to a narrower T must stay below `high`
        });
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::randn(shape_t shape) requires properties::fractional_number<T> {
        return randn(std::move(shape), T{0}, T{1});
    }

    template<typename T>
    tensor<T> tensor<T>::randn(shape_t shape, T mean, T stddev) requires properties::fractional_number<T> {
        if (stddev < T{0} || !(stddev == stddev)) log::raise<log::code::stddev_negative>("randn()", static_cast<long double>(stddev));
        tensor result = empty(std::move(shape));
        std::normal_distribution<double> normal(static_cast<double>(static_cast<long double>(mean)),
                                                static_cast<double>(static_cast<long double>(stddev)));
        result.generate([&](auto& engine) { return static_cast<T>(static_cast<long double>(normal(engine))); });
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::randint(T low, T high, shape_t shape)
        requires properties::whole_number<T>
    {
        if (!(low < high)) log::raise<log::code::range_empty>("randint()", static_cast<long double>(low), static_cast<long double>(high));
        tensor result = empty(std::move(shape));
        // Offsets from `low` are computed modulo 2^64, which is exact for any range that fits.
        const auto first = static_cast<unsigned long long>(low);
        const auto span = static_cast<unsigned long long>(high) - first;
        std::uniform_int_distribution<unsigned long long> offset(0, span - 1);
        result.generate([&](auto& engine) { return static_cast<T>(first + offset(engine)); });
        return result;
    }

    // ---- gradient-tracking variants ----------------------------------------
    template<typename T>
    tensor<T> tensor<T>::rand(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T> {
        tensor result = rand(std::move(shape));
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::rand(shape_t shape, T low, T high, autograd::requires_grad_t)
        requires properties::fractional_number<T>
    {
        tensor result = rand(std::move(shape), low, high);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::randn(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T> {
        tensor result = randn(std::move(shape));
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::randn(shape_t shape, T mean, T stddev, autograd::requires_grad_t)
        requires properties::fractional_number<T>
    {
        tensor result = randn(std::move(shape), mean, stddev);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::randint(T low, T high, shape_t shape, autograd::requires_grad_t)
        requires properties::whole_number<T>
    {
        tensor result = randint(low, high, std::move(shape));
        result.init_leaf_grad();   // integers cannot carry gradients: reports grad_needs_float
        return result;
    }
}
