#pragma once

/**
 * @file algorithms.hpp
 * @brief Names of the element-wise operations an accelerator can run (no library dependency).
 */

namespace cognitive::backend {
    /// Element-wise binary operations oneDNN has a primitive for.
    enum class binary_alg { none, add, sub, mul, div, max, min };
    /// Element-wise unary operations oneDNN has a primitive for.
    enum class unary_alg { none, abs, sqrt, exp, log, square, clip };

    constexpr const char* to_string(binary_alg a) noexcept {
        switch (a) {
            case binary_alg::add: return "add";
            case binary_alg::sub: return "subtract";
            case binary_alg::mul: return "multiply";
            case binary_alg::div: return "divide";
            case binary_alg::max: return "maximum";
            case binary_alg::min: return "minimum";
            default:              return "binary operation";
        }
    }
    constexpr const char* to_string(unary_alg a) noexcept {
        switch (a) {
            case unary_alg::abs:    return "abs";
            case unary_alg::sqrt:   return "sqrt";
            case unary_alg::exp:    return "exp";
            case unary_alg::log:    return "log";
            case unary_alg::square: return "square";
            case unary_alg::clip:   return "clamp";
            default:                return "unary operation";
        }
    }
}
