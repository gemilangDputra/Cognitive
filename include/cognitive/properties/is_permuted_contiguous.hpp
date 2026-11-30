#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/properties/is_contiguous.hpp>

namespace cognitive::properties {
    /**
     * @brief Checks whether a tensor has a contiguous memory arrangement under a dimension permutation.
     *
     * Determines contiguity by ordering dimensions according to their
     * strides and validating the resulting memory arrangement.
     * Returns false if the tensor is already contiguous in its
     * declared layout.
     *
     * @tparam Tensor Tensor-like type.
     * @param tensor Tensor to inspect.
     * @return true if the tensor is contiguous under a different dimension order.
     */
    template<tensor_like Tensor>
    bool is_permuted_contiguous(const Tensor& tensor) {
        const auto& shape = tensor.shape();
        const auto& stride = tensor.stride();

        const std::size_t ndim = tensor.ndim();

        // A permutation requires at least two dimensions and consistent metadata.
        if (ndim < 2 ||
            shape.size() != ndim ||
            stride.size() != ndim) {
            return false;
        }

        std::vector<std::size_t> dimensions(ndim);
        for (std::size_t i = 0; i < ndim; ++i) {
            dimensions[i] = i;
        }

        // Evaluate memory arrangement independently of logical dimension order.
        std::sort(
            dimensions.begin(),
            dimensions.end(),
            [&](std::size_t a, std::size_t b) {
                return stride[a] < stride[b];
            }
        );

        std::size_t expected = 1;

        for (std::size_t dim : dimensions) {
            // Singleton dimensions do not affect memory contiguity.
            if (shape[dim] <= 1) {
                continue;
            }

            if (stride[dim] != expected) {
                return false;
            }

            // Prevent overflow when calculating the expected memory span.
            if (expected > std::numeric_limits<std::size_t>::max() / shape[dim]) {
                return false;
            }

            expected *= shape[dim];
        }

        return !is_contiguous(tensor);
    }
}