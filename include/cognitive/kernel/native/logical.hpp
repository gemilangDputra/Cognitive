#pragma once

#include <cstddef>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file logical.hpp
 * @brief `tensor::all` / `tensor::any`: the loops.
 */

namespace cognitive {
    template<typename T>
    bool tensor<T>::all() const requires properties::truthy<T> {
        if (size_ == 0) return true;
        const auto in = request_read();
        bool result = true;
        if (detail::is_flat(*this)) {
            const T* p = in.data() + geo_.offset;
            for (std::size_t i = 0; i < size_ && result; ++i) result = static_cast<bool>(p[i]);
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { result = result && static_cast<bool>(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        return result;
    }

    template<typename T>
    bool tensor<T>::any() const requires properties::truthy<T> {
        if (size_ == 0) return false;
        const auto in = request_read();
        bool result = false;
        if (detail::is_flat(*this)) {
            const T* p = in.data() + geo_.offset;
            for (std::size_t i = 0; i < size_ && !result; ++i) result = static_cast<bool>(p[i]);
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { result = result || static_cast<bool>(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        return result;
    }

    template<typename T>
    tensor<bool> tensor<T>::all(std::ptrdiff_t dim, bool keepdim) const requires properties::truthy<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "all()");
        return detail::reduce_dim<bool>(*this, d, keepdim, [](const T* p, std::size_t step, std::size_t n) {
            for (std::size_t k = 0; k < n; ++k, p += step) if (!static_cast<bool>(*p)) return false;
            return true;
        });
    }

    template<typename T>
    tensor<bool> tensor<T>::any(std::ptrdiff_t dim, bool keepdim) const requires properties::truthy<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "any()");
        return detail::reduce_dim<bool>(*this, d, keepdim, [](const T* p, std::size_t step, std::size_t n) {
            for (std::size_t k = 0; k < n; ++k, p += step) if (static_cast<bool>(*p)) return true;
            return false;
        });
    }
}
