#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <optional>
#include <string_view>
#include <type_traits>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/unary_math.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file power.hpp
 * @brief Element functors of ops/power.hpp.
 */

namespace cognitive::functor {
    struct power {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::pow;
        template<class T> T operator()(const T& x, const T& e) const {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::pow(x, e));
            else return static_cast<T>(std::pow(static_cast<long double>(x), static_cast<long double>(e)));
        }
    };
}
