#pragma once

/**
 * @file kernel/opencl/opencl.hpp
 * @brief Host side of kernel/opencl/program/tensor.cl: type names, operation numbers, kernel lookup.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/device/opencl/runtime.hpp>
#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/text.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>

namespace cognitive::detail::cl {
    // Same order as the cases in tensor.cl.
    enum class unary_op {
        identity, neg, abs, sign, square, sqrt, exp, log, floor, ceil, trunc, round,
        sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh,
        cbrt, rsqrt, reciprocal, log2, log10, exp2
    };
    enum class binary_op {
        add, sub, mul, div, maximum, minimum, pow,
        // used by backward only
        share_max, share_min, not_less, same_extreme, pow_dx, pow_de, zero_where_zero,
        // integers only
        bit_and, bit_or, bit_xor
    };
    enum class compare_op { equal, not_equal, less, greater, less_equal, greater_equal, logical_and, logical_or };
    /// `s OP x` is `x mirrored(OP) s`.
    constexpr compare_op mirrored(compare_op op) noexcept {
        switch (op) {
            case compare_op::less:          return compare_op::greater;
            case compare_op::greater:       return compare_op::less;
            case compare_op::less_equal:    return compare_op::greater_equal;
            case compare_op::greater_equal: return compare_op::less_equal;
            default:                        return op;
        }
    }

    enum class reduce_op { sum, max, min };

    /// The OpenCL C name of `T`, chosen by size and signedness (`long` differs between platforms).
    template<class T>
    constexpr const char* type_name() noexcept {
        if constexpr (std::is_same_v<T, float>) return "float";
        else if constexpr (std::is_same_v<T, double>) return "double";
        else {
            static_assert(std::is_integral_v<T>, "no OpenCL type for this element type");
            constexpr bool s = std::is_signed_v<T>;
            if constexpr (sizeof(T) == 1) return s ? "char" : "uchar";
            else if constexpr (sizeof(T) == 2) return s ? "short" : "ushort";
            else if constexpr (sizeof(T) == 4) return s ? "int" : "uint";
            else return s ? "long" : "ulong";
        }
    }

    template<class T>
    device::opencl::task& kernel(const std::shared_ptr<device::opencl::context>& ctx, const char* name, int op = 0) {
        std::string options = std::string("-DT=") + type_name<T>() + " -DOP=" + std::to_string(op);
        if constexpr (std::is_floating_point_v<T>) options += " -DCOGNITIVE_FLOATING";
        if constexpr (std::is_same_v<T, double>) options += " -DCOGNITIVE_FP64";
        return device::opencl::cached_task(ctx, "tensor.cl", name, options);
    }

    /// The `convert` kernel from `From` to `To`.
    template<class From, class To>
    device::opencl::task& convert_kernel(const std::shared_ptr<device::opencl::context>& ctx) {
        std::string options = std::string("-DT=") + type_name<From>() + " -DOP=0 -DU=" + type_name<To>();
        if constexpr (std::is_floating_point_v<From>) options += " -DCOGNITIVE_FLOATING";
        if constexpr (std::is_same_v<From, double> || std::is_same_v<To, double>) options += " -DCOGNITIVE_FP64";
        return device::opencl::cached_task(ctx, "tensor.cl", "convert", options);
    }

    /// Shape or strides as a `ulong8` kernel argument.
    inline cl_ulong8 pack(const shape_t& values, std::string_view where) {
        if (values.size() > 8) {
            log::raise<log::code::opencl_usage>(where, "OpenCL tensors compute with at most 8 dimensions");
        }
        cl_ulong8 packed{};
        for (std::size_t d = 0; d < values.size(); ++d) packed.s[d] = static_cast<cl_ulong>(values[d]);
        return packed;
    }
}
#endif
