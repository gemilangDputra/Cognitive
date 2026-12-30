#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file kernel/onednn/softplus_onednn.hpp
 * @brief oneDNN softplus kernel (eltwise soft_relu), used by `activation::softplus` and `softplus_`.
 */

#include <cstddef>

#include <cognitive/kernel/onednn/onednn.hpp>

#if COGNITIVE_HAS_ONEDNN
namespace cognitive::backend {
    /// `out[i] = log(1 + exp(in[i]))` for `n` packed floats. `in` and `out` may be the same array.
    inline bool softplus(const float* in, float* out, std::size_t n) noexcept {
        // alpha = 1: newer oneDNN computes log(1 + exp(alpha x)) / alpha, older versions ignore it
        if (!eltwise(dnnl::algorithm::eltwise_soft_relu, in, out, n, 1.0f)) return false;
        // log(1 + exp(x)) rounded in float can dip just below 0 (seen near x = -20); softplus is never negative
        for (std::size_t i = 0; i < n; ++i) out[i] = out[i] < 0.0f ? 0.0f : out[i];   // NaN stays NaN
        return true;
    }
}
#endif
