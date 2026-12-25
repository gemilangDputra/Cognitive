#pragma once

#include <cstddef>
#include <limits>

#include <cognitive/geometry/layout.hpp>
#include <cognitive/properties/is_like_tensor.hpp>

namespace cognitive::properties {
    /**
     * @brief Checks whether a tensor has contiguous memory layout.
     *
     * Determines contiguity by validating the stride pattern
     * against the expected memory order of the tensor's layout.
     *
     * @tparam Tensor Tensor-like type.
     * @param tensor Tensor to inspect.
     * @return true if the tensor is contiguous, false otherwise.
     */
    template<tensor_like Tensor>
    bool is_contiguous(const Tensor& tensor) {
        const auto& shape = tensor.shape();
        const auto& stride = tensor.stride();

        // Reject inconsistent tensor metadata.
        if (tensor.ndim() != shape.size() ||
            shape.size() != stride.size()) {
            return false;
        }

        // Scalars have no dimensions and are inherently contiguous.
        if (tensor.ndim() == 0) {
            return true;
        }

        std::size_t expected = 1;

        auto check_dimension = [&](std::size_t i) {
            // Singleton dimensions do not affect memory contiguity.
            if (shape[i] > 1 && stride[i] != expected) {
                return false;
            }

            // Prevent overflow in expected stride calculation.
            if (shape[i] != 0 &&
                expected > std::numeric_limits<std::size_t>::max() / shape[i]) {
                return false;
            }

            expected *= shape[i];
            return true;
        };

        if (tensor.layout() == layout::row_major) {
            // Validate strides in row-major memory order.
            for (std::size_t i = tensor.ndim(); i-- > 0;) {
                if (!check_dimension(i)) {
                    return false;
                }
            }
        }
        else if (tensor.layout() == layout::column_major) {
            // Validate strides in column-major memory order.
            for (std::size_t i = 0; i < tensor.ndim(); ++i) {
                if (!check_dimension(i)) {
                    return false;
                }
            }
        }
        else {
            // Contiguity cannot be determined for unsupported layouts.
            return false;
        }

        return true;
    }
}