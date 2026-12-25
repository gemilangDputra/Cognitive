#pragma once

#include <vector>

#include <cognitive/geometry/reshape.hpp>
#include <cognitive/tensor/declaration.hpp>
#include <cognitive/tensor/views.hpp>

/**
 * @file reshape.hpp
 * @brief reshape and flatten: views only, they never copy.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::reshape(std::span<const std::ptrdiff_t> spec) {
        return derive([target = std::vector<std::ptrdiff_t>(spec.begin(), spec.end())](const geometry& g) {
            return shape::reshape(g, target, "reshape()");
        }, "Reshape");
    }
    template<typename T>
    tensor<T> tensor<T>::reshape(std::span<const std::ptrdiff_t> spec) const {
        return derive([target = std::vector<std::ptrdiff_t>(spec.begin(), spec.end())](const geometry& g) {
            return shape::reshape(g, target, "reshape()");
        }, "Reshape");
    }
    template<typename T>
    tensor<T> tensor<T>::reshape(std::initializer_list<std::ptrdiff_t> spec) {
        return reshape(std::span<const std::ptrdiff_t>(spec.begin(), spec.size()));
    }
    template<typename T>
    tensor<T> tensor<T>::reshape(std::initializer_list<std::ptrdiff_t> spec) const {
        return reshape(std::span<const std::ptrdiff_t>(spec.begin(), spec.size()));
    }

    template<typename T>
    tensor<T> tensor<T>::flatten(std::ptrdiff_t start_dim, std::ptrdiff_t end_dim) {
        return derive([=](const geometry& g) { return shape::flatten(g, start_dim, end_dim, "flatten()"); },
                      "Flatten");
    }
    template<typename T>
    tensor<T> tensor<T>::flatten(std::ptrdiff_t start_dim, std::ptrdiff_t end_dim) const {
        return derive([=](const geometry& g) { return shape::flatten(g, start_dim, end_dim, "flatten()"); },
                      "Flatten");
    }
}
