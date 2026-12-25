#pragma once

#include <concepts>
#include <cstddef>
#include <vector>

#include <cognitive/geometry/layout.hpp>

namespace cognitive::properties {
    /// Duck typing: anything that exposes the geometry of a tensor is tensor-like.
    template<typename T>
    concept tensor_like = requires(const T& tensor) {
        { tensor.shape()  } -> std::same_as<const std::vector<std::size_t>&>;
        { tensor.stride() } -> std::same_as<const std::vector<std::size_t>&>;
        { tensor.ndim()   } -> std::convertible_to<std::size_t>;
        { tensor.offset() } -> std::convertible_to<std::size_t>;
        { tensor.layout() } -> std::same_as<layout>;
    };
}
