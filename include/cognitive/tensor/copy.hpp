#pragma once

#include <algorithm>

#include <cognitive/autograd/record.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file copy.hpp
 * @brief copy() (deep) and detach() (cut from the graph), and the element copy they use.
 */

namespace cognitive {
    /// Copies the elements of `source` (same shape) into this tensor: a fresh one (`copy`) or a writable view
    /// of one that nothing else reads or writes meanwhile (`cat`, `stack` fill slices of their result).
    template<typename T>
    void tensor<T>::copy_elements_from(const tensor& source) {
        if (size_ == 0) return;

        const auto in_access = source.request_read();
        auto out_access = data_->request_write();
        const T* in = in_access.data();
        T* out = out_access.data();

        if (source.layout() == layout_ && properties::is_contiguous(source) && properties::is_contiguous(*this)) {
            std::copy_n(in + source.offset(), size_, out + geo_.offset);   // one flat copy
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t from, std::size_t to) { out[to] = in[from]; },
                                    detail::operand{&source.stride(), source.offset()},
                                    detail::operand{&geo_.stride, geo_.offset});
        }
    }

    template<typename T>
    tensor<T> tensor<T>::copy() const {
        tensor result = empty(geo_.shape, layout_);
        result.copy_elements_from(*this);

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(result, "Copy", std::array{this}, [](const tensor& grad) {
                    autograd::grad_list<T> r;
                    r.emplace_back(grad);   // identity
                    return r;
                });
            }
        }
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::detach() const {
        require_storage("detach()");
        return tensor(data_, geo_, layout_, read_only_);
    }
}
