#pragma once

#include <utility>

#include <cognitive/autograd/node.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file constructors.hpp
 * @brief Construction, copy and move of `tensor<T>`.
 */

namespace cognitive {
    // ---- from nested braces ----------------------------------------------
    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 1> values, cognitive::layout lay)
        : tensor(detail::flat_tag{}, detail::flatten<T>(values), lay) {}

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 2> values, cognitive::layout lay)
        : tensor(detail::flat_tag{}, detail::flatten<T>(values), lay) {}

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 3> values, cognitive::layout lay)
        : tensor(detail::flat_tag{}, detail::flatten<T>(values), lay) {}

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 4> values, cognitive::layout lay)
        : tensor(detail::flat_tag{}, detail::flatten<T>(values), lay) {}

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 1> values, autograd::requires_grad_t, cognitive::layout lay)
        : tensor(values, lay) { init_leaf_grad(); }

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 2> values, autograd::requires_grad_t, cognitive::layout lay)
        : tensor(values, lay) { init_leaf_grad(); }

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 3> values, autograd::requires_grad_t, cognitive::layout lay)
        : tensor(values, lay) { init_leaf_grad(); }

    template<typename T>
    tensor<T>::tensor(detail::nested_list_t<T, 4> values, autograd::requires_grad_t, cognitive::layout lay)
        : tensor(values, lay) { init_leaf_grad(); }

    // ---- copy / move -------------------------------------------------------
    template<typename T>
    tensor<T>::tensor(const tensor& other) = default;

    /// A moved-from tensor is valid, empty, 1-d of shape (0).
    template<typename T>
    tensor<T>::tensor(tensor&& other) noexcept
        : geo_(std::move(other.geo_)),
          size_(other.size_),
          layout_(other.layout_),
          read_only_(other.read_only_),
          data_(std::move(other.data_)),
          grad_fn_(std::move(other.grad_fn_)) {
        other.geo_ = geometry{{0}, {1}, 0};
        other.size_ = 0;
        other.read_only_ = false;
    }

    template<typename T>
    tensor<T>& tensor<T>::operator=(const tensor& other) = default;

    template<typename T>
    tensor<T>& tensor<T>::operator=(tensor&& other) noexcept {
        if (this != &other) {
            geo_ = std::move(other.geo_);
            size_ = other.size_;
            layout_ = other.layout_;
            read_only_ = other.read_only_;
            data_ = std::move(other.data_);
            grad_fn_ = std::move(other.grad_fn_);
            other.geo_ = geometry{{0}, {1}, 0};
            other.size_ = 0;
            other.read_only_ = false;
        }
        return *this;
    }

    // ---- private constructors ---------------------------------------------
    template<typename T>
    tensor<T>::tensor(std::shared_ptr<device::cpu::storage<T>> data, geometry geo,
                      cognitive::layout lay, bool read_only)
        : geo_(std::move(geo)),
          size_(shape::checked_numel(geo_.shape, "tensor()")),
          layout_(lay),
          read_only_(read_only),
          data_(std::move(data)) {
        if (geo_.stride.size() != geo_.shape.size()) {
            log::raise<log::code::geometry_rank>("tensor()", shape_text(geo_.shape), shape_text(geo_.stride));
        }
    }

    template<typename T>
    tensor<T>::tensor(detail::uninitialized_tag, shape_t shape, cognitive::layout lay)
        : geo_{std::move(shape), {}, 0},
          size_(shape::checked_numel(geo_.shape, "tensor()")),
          layout_(lay),
          data_(device::cpu::make_storage<T>(size_)) {
        geo_.stride = contiguous_stride(geo_.shape, lay);
    }

    template<typename T>
    tensor<T>::tensor(detail::flat_tag, shape_t shape, std::span<const T> values, cognitive::layout lay)
        : tensor(detail::uninitialized_tag{}, std::move(shape), lay) {
        shape::require_value_count(values.size(), geo_.shape, "tensor()");
        if (values.empty()) return;

        auto access = data_->request_write();
        T* out = access.data();
        if (lay == cognitive::layout::row_major) {
            std::copy(values.begin(), values.end(), out);
        } else {
            // Logical order is row-major; memory order is column-major.
            std::size_t next = 0;
            detail::for_each_offset(geo_.shape, [&](std::size_t at) { out[at] = values[next++]; },
                                    detail::operand{&geo_.stride, 0});
        }
    }

    template<typename T>
    tensor<T>::tensor(detail::flat_tag, detail::flat_list<T>&& flat, cognitive::layout lay)
        : tensor(detail::flat_tag{}, std::move(flat.shape),
                 std::span<const T>(flat.values.get(), flat.count), lay) {}
}
