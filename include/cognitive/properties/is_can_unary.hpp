#pragma once

#include <concepts>

/**
 * @file is_can_unary.hpp
 * @brief Duck-typing concepts for unary operators.
 */

namespace cognitive::properties {
    /// `-a` compiles and gives something convertible to `R`.
    template<class A, class R = A>
    concept can_neg = requires(const A& a) {
        { -a } -> std::convertible_to<R>;
    };
}
