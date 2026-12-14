#pragma once

/**
 * @file algorithms.hpp
 * @brief Names of the element-wise operations an accelerator can run (no library dependency).
 */

namespace cognitive::backend {
    /// Element-wise binary operations oneDNN has a primitive for.
    enum class binary_alg { none, add, sub, mul, div, max, min };
    /// Element-wise unary operations oneDNN has a primitive for.
    enum class unary_alg { none, abs, sqrt, exp, log, square, clip, relu, tanh, logistic, gelu_erf };

    /// Element-wise binary operations Eigen runs (`pow` has no oneDNN primitive).
    enum class eigen_binary { none, add, sub, mul, div, max, min, pow };
    /// Element-wise unary operations Eigen runs. `trunc`, `cbrt` and `exp2` are listed but have no kernel
    /// (Eigen 3.4 has none of them).
    enum class eigen_unary {
        none, abs, square, sqrt, exp, log, floor, ceil, trunc, round, sign, clamp, clamp_min, clamp_max,
        sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh,
        cbrt, rsqrt, reciprocal, sigmoid, log2, log10, exp2, relu
    };

    /// True when Eigen has a kernel for the operation.
    constexpr bool eigen_supported(eigen_unary k) noexcept {
        return k != eigen_unary::none && k != eigen_unary::trunc && k != eigen_unary::cbrt && k != eigen_unary::exp2;
    }

    constexpr const char* to_string(eigen_binary a) noexcept {
        switch (a) {
            case eigen_binary::add: return "add";
            case eigen_binary::sub: return "subtract";
            case eigen_binary::mul: return "multiply";
            case eigen_binary::div: return "divide";
            case eigen_binary::max: return "maximum";
            case eigen_binary::min: return "minimum";
            case eigen_binary::pow: return "pow";
            default:                return "binary operation";
        }
    }
    constexpr const char* to_string(eigen_unary a) noexcept {
        switch (a) {
            case eigen_unary::abs:       return "abs";
            case eigen_unary::square:    return "square";
            case eigen_unary::sqrt:      return "sqrt";
            case eigen_unary::exp:       return "exp";
            case eigen_unary::log:       return "log";
            case eigen_unary::floor:     return "floor";
            case eigen_unary::ceil:      return "ceil";
            case eigen_unary::trunc:     return "trunc";
            case eigen_unary::round:     return "round";
            case eigen_unary::sign:      return "sign";
            case eigen_unary::clamp:     return "clamp";
            case eigen_unary::clamp_min: return "clamp_min";
            case eigen_unary::clamp_max: return "clamp_max";
            case eigen_unary::sin: return "sin";
            case eigen_unary::cos: return "cos";
            case eigen_unary::tan: return "tan";
            case eigen_unary::asin: return "asin";
            case eigen_unary::acos: return "acos";
            case eigen_unary::atan: return "atan";
            case eigen_unary::sinh: return "sinh";
            case eigen_unary::cosh: return "cosh";
            case eigen_unary::tanh: return "tanh";
            case eigen_unary::asinh: return "asinh";
            case eigen_unary::acosh: return "acosh";
            case eigen_unary::atanh: return "atanh";
            case eigen_unary::cbrt: return "cbrt";
            case eigen_unary::rsqrt: return "rsqrt";
            case eigen_unary::reciprocal: return "reciprocal";
            case eigen_unary::sigmoid: return "sigmoid";
            case eigen_unary::log2: return "log2";
            case eigen_unary::log10: return "log10";
            case eigen_unary::exp2: return "exp2";
            case eigen_unary::relu: return "relu";
            default:                     return "unary operation";
        }
    }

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
            case unary_alg::relu:     return "relu";
            case unary_alg::tanh:     return "tanh";
            case unary_alg::logistic: return "sigmoid";
            case unary_alg::gelu_erf: return "gelu";
            default:                return "unary operation";
        }
    }
}
