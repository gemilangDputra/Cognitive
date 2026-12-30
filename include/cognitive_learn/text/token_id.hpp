#pragma once

/**
 * @file text/token_id.hpp
 * @brief How token ids meet element types: what encode may write and what decode may read.
 *
 * Token ids are std::int64_t inside the tokenizer. The types around them are duck-typed:
 *   encode_dtype_like<T>  int64 can be cast to T; encode writes T.
 *   decode_dtype_like<T>  T can be cast to int64; decode reads T.
 * The concepts check only that the cast compiles. Whether a value survives is checked per value:
 *   exact_from_id<T>(id)   encode: the id comes back unchanged from T, else nothing.
 *   whole_to_id(value)     decode: the value is a whole number inside the int64 range, else nothing.
 *   nearest_to_id(value)   decode: the nearest id, and whether the value already was that id.
 *
 * A float coming out of a model is rarely exactly 4: it is 3.98. `id_rounding` says what decode
 * does with such a value: round it (`nearest`, the default, with one warning per call) or refuse it
 * (`reject`). NaN, Inf and values outside the int64 range are never rounded, they are errors.
 *
 * `read_flat(tensor)` gives the elements of any tensor (view, permuted, non-contiguous) in logical
 * row-major order; it is how decode reads its input.
 */

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#include <cognitive/geometry/iterate.hpp>           // for_each_offset
#include <cognitive/properties/is_can_cast.hpp>   // can_cast
#include <cognitive/tensor/core.hpp>              // tensor
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::text {
    template<class T>
    concept encode_dtype_like = requires { T{}; } && properties::can_cast<std::int64_t, T>;

    template<class T>
    concept decode_dtype_like = properties::can_cast<T, std::int64_t>;

    /// The id stored as T, or nothing if T cannot hold this id exactly.
    template<encode_dtype_like T>
    std::optional<T> exact_from_id(std::int64_t id) {
        const T value = static_cast<T>(id);
        if (static_cast<std::int64_t>(value) != id) return std::nullopt;
        return value;
    }

    /// The value as an int64 id, or nothing if it is a fraction or outside the int64 range.
    /// A fraction is rejected, never rounded: 3.7 does not become token 3.
    template<decode_dtype_like T>
    std::optional<std::int64_t> whole_to_id(T value) {
        // Range check first: casting an out-of-range float to int64 is undefined behaviour.
        constexpr long double limit = 9223372036854775808.0L;  // 2^63
        const auto wide = static_cast<long double>(value);
        if (!(wide >= -limit && wide < limit)) return std::nullopt;

        const auto as_int = static_cast<std::int64_t>(value);
        if (static_cast<T>(as_int) != value) return std::nullopt;
        return as_int;
    }

    /// What decode does with a value that is not a whole number.
    enum class id_rounding {
        nearest,   ///< round to the nearest id (halves away from zero) and warn once per call
        reject     ///< raise an error
    };

    /// A token id read from a value, and whether the value already was exactly that id.
    struct id_value {
        std::int64_t id;
        bool exact;
    };

    /// The id nearest to the value, or nothing for NaN, Inf and values outside the int64 range.
    template<decode_dtype_like T>
    std::optional<id_value> nearest_to_id(T value) {
        if constexpr (std::integral<T>) {
            // Whole by nature. Only an unsigned 64-bit value can be too large.
            if constexpr (std::is_unsigned_v<T> && sizeof(T) >= sizeof(std::int64_t)) {
                if (value > static_cast<T>(std::numeric_limits<std::int64_t>::max())) return std::nullopt;
            }
            return id_value{static_cast<std::int64_t>(value), true};
        } else {
            const auto wide = static_cast<long double>(value);
            if (!std::isfinite(wide)) return std::nullopt;

            constexpr long double limit = 9223372036854775808.0L;  // 2^63
            const long double rounded = std::roundl(wide);
            if (!(rounded >= -limit && rounded < limit)) return std::nullopt;
            return id_value{static_cast<std::int64_t>(rounded), wide == rounded};
        }
    }

    /// The largest id T holds exactly (what the "max" of a text_id_overflow report shows).
    template<encode_dtype_like T>
    constexpr std::int64_t max_exact_id() noexcept {
        constexpr std::int64_t top = std::numeric_limits<std::int64_t>::max();
        if constexpr (std::is_floating_point_v<T>) {
            // Every integer up to 2^digits is exact in a float type.
            constexpr int bits = std::numeric_limits<T>::digits;
            return bits >= 63 ? top : (std::int64_t{1} << bits);
        } else if constexpr (std::numeric_limits<T>::is_integer) {
            constexpr auto limit = std::numeric_limits<T>::max();
            return static_cast<unsigned long long>(limit) >= static_cast<unsigned long long>(top)
                       ? top
                       : static_cast<std::int64_t>(limit);
        } else {
            return top;   // a type that says nothing about itself: the check per value decides
        }
    }

    /// The elements of `t` in logical (row-major) order, whatever its strides.
    template<class T>
    std::vector<T> read_flat(const tensor<T>& t) {
        std::vector<T> values;
        values.reserve(t.size());
        if (t.size() == 0) return values;

        const auto access = t.request_read();
        const T* data = access.data();
        ::cognitive::detail::for_each_offset(t.shape(), [&](std::size_t at) { values.push_back(data[at]); },
                                ::cognitive::detail::operand{&t.stride(), t.offset()});
        return values;
    }
}
