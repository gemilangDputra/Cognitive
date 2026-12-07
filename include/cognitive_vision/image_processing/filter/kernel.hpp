#pragma once

#include <cstddef>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/filter/kernel.hpp
 * @brief Filter kernels as tensors: `gaussian_kernel`.
 */

namespace cognitive::vision::filter {
    /// 1-d Gaussian kernel of odd length `ksize` that sums to 1. With `sigma <= 0` the sigma is derived
    /// from the size like OpenCV does (`0.3 * ((ksize - 1) / 2 - 1) + 0.8`).
    tensor<float> gaussian_kernel(std::size_t ksize, double sigma = 0.0);
}
