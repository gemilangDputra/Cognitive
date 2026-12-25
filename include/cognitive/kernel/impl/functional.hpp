#pragma once

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <cstdint>
#include <cognitive/ops/arg_extrema.hpp>
#include <cognitive/ops/dot.hpp>
#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/logical.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/ops/norm.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file functional.hpp
 * @brief Implementation behind cognitive/ops/functional.hpp: validation, kernel calls, autograd.
 */

namespace cognitive {
    namespace detail {
        template<class X> inline constexpr bool is_tensor_v = false;
        template<class T> inline constexpr bool is_tensor_v<tensor<T>> = true;
        template<class X> concept tensor_arg = is_tensor_v<std::remove_cvref_t<X>>;
    }
}
