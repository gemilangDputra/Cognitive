#include <cmath>

#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/unary_math.hpp>
#include "detail/checks.hpp"
#include <cognitive_vision/image_processing/filter/kernel.hpp>

namespace cognitive::vision::filter {
    tensor<float> gaussian_kernel(std::size_t ksize, double sigma) {
        detail::require_odd(ksize, "gaussian_kernel()");
        if (sigma <= 0.0) sigma = 0.3 * ((static_cast<double>(ksize) - 1.0) * 0.5 - 1.0) + 0.8;
        const float radius = static_cast<float>(ksize / 2);
        const tensor<float> x = tensor<float>::linspace(-radius, radius, ksize);
        const float coeff = static_cast<float>(-0.5 / (sigma * sigma));
        const tensor<float> weights = (x * x * coeff).exp();
        return weights / weights.sum();   // sums to 1
    }
}
