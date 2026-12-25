#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>
#include <cognitive_learn/kernel/native/embedding_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file embedding.hpp
 * @brief Implementation behind cognitive_learn/functional/embedding.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {

        /// An id type: behaves like a number (not `bool`). Built-in integers and floats qualify, and so does
        /// any user-defined number that converts to `long double`.
        template<class I>
        concept embedding_id = properties::number_like<I> && !std::is_same_v<I, bool>;
    }
}
