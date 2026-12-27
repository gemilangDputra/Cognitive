#pragma once

#include <algorithm>
#include <array>

#include <cognitive/config.hpp>
#include <cognitive/autograd/mode.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/geometry/views.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file access.hpp
 * @brief Reading and writing elements: locks, at, item, fill, operator().
 */

namespace cognitive {
    template<typename T>
    void tensor<T>::require_storage(std::string_view where) const {
        if (!data_) log::raise<log::code::no_storage>(where);
    }

    template<typename T>
    void tensor<T>::require_writable(std::string_view where) const {
        if (read_only_) log::raise<log::code::read_only_write>(where);
    }

    /// Writable, and not part of a recorded graph: an in-place write is not recorded, so its gradient would be wrong.
    template<typename T>
    void tensor<T>::require_in_place(std::string_view where) const {
        require_writable(where);
        if (requires_grad() && autograd::is_grad_enabled()) log::raise<log::code::inplace_requires_grad>(where);
    }

    template<typename T>
    tensor<T> tensor<T>::to(cognitive::device::kind target) const {
        if (target != cognitive::device::kind::cpu) {
            log::raise<log::code::device_unsupported>("to()", cognitive::device::to_string(target));
        }
        return *this;
    }

    template<typename T>
    template<cognitive::device::kind D>
    cognitive::tensor<T, D> tensor<T>::to() const {
        if constexpr (D == cognitive::device::kind::cpu) {
            return *this;
        } else {
            static_assert(D == cognitive::device::kind::opencl && COGNITIVE_HAS_OPENCL,
                          "cognitive: this device is not available in this build");
            if (requires_grad() && autograd::is_grad_enabled()) {
                log::raise<log::code::device_unsupported>("to(): a tensor that requires grad (use detach())",
                                                          cognitive::device::to_string(D));
            }
            return cognitive::tensor<T, D>::from_host(*this);
        }
    }

    template<typename T>
    device::cpu::read_access<T> tensor<T>::request_read() const {
        require_storage("request_read()");
        return data_->request_read();
    }

    template<typename T>
    device::cpu::write_access<T> tensor<T>::request_write() {
        require_storage("request_write()");
        require_writable("request_write()");
        return data_->request_write();
    }

    template<typename T>
    T tensor<T>::at(std::initializer_list<std::size_t> indices) const {
        shape::require_index_count(indices.size(), geo_.shape, "at()");

        std::size_t position = geo_.offset;
        std::size_t dim = 0;
        for (std::size_t index : indices) {
            if (index >= geo_.shape[dim]) {
                log::raise<log::code::at_out_of_range>("at()", index, dim, geo_.shape[dim]);
            }
            position += index * geo_.stride[dim];
            ++dim;
        }
        return request_read().data()[position];
    }

    template<typename T>
    T tensor<T>::item() const {
        if (size_ != 1) log::raise<log::code::item_count>("item()", size_, shape_text(geo_.shape));
        return request_read().data()[geo_.offset];
    }

    template<typename T>
    void tensor<T>::fill(const T& value) {
        require_storage("fill()");
        require_in_place("fill()");
        if (size_ == 0) return;

        auto access = data_->request_write();
        T* data = access.data();
        if (properties::is_contiguous(*this)) {
            std::fill_n(data + geo_.offset, size_, value);
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t at) { data[at] = value; },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
    }

    /// Position in the storage of the element at `indices` (negative allowed).
    template<typename T>
    std::size_t tensor<T>::element_position(std::span<const std::ptrdiff_t> indices) const {
        shape::require_index_count(indices.size(), geo_.shape, "operator()");
        std::size_t position = geo_.offset;
        for (std::size_t d = 0; d < indices.size(); ++d) {
            position += shape::normalize_index(indices[d], geo_.shape[d], d, "operator()") * geo_.stride[d];
        }
        return position;
    }

    /// Writes through a broadcast view hit the same element several times.
    template<typename T>
    void tensor<T>::warn_if_broadcast(std::string_view where) const {
        for (std::size_t d = 0; d < geo_.shape.size(); ++d) {
            if (geo_.shape[d] > 1 && geo_.stride[d] == 0) {
                log::warn<log::code::broadcast_write>(where, d, geo_.shape[d]);
                return;
            }
        }
    }

    template<typename T>
    template<class... Idx>
        requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
    auto tensor<T>::operator()(const Idx&... idx) {
        if constexpr ((detail::integer_index<Idx> && ...)) {
            require_storage("operator()");
            warn_if_broadcast("operator()");
            const std::array<std::ptrdiff_t, sizeof...(Idx)> at{static_cast<std::ptrdiff_t>(idx)...};
            return element_ref<T>(data_, element_position(at), read_only_);
        } else {
            const std::array<shape::index_spec, sizeof...(Idx)> specs{detail::to_spec(idx)...};
            return derive([specs](const geometry& g) { return shape::index_view(g, specs, "operator()"); },
                          "Index");
        }
    }

    template<typename T>
    template<class... Idx>
        requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
    auto tensor<T>::operator()(const Idx&... idx) const {
        if constexpr ((detail::integer_index<Idx> && ...)) {
            const std::array<std::ptrdiff_t, sizeof...(Idx)> at{static_cast<std::ptrdiff_t>(idx)...};
            return request_read().data()[element_position(at)];
        } else {
            const std::array<shape::index_spec, sizeof...(Idx)> specs{detail::to_spec(idx)...};
            return derive([specs](const geometry& g) { return shape::index_view(g, specs, "operator()"); },
                          "Index");
        }
    }
}
