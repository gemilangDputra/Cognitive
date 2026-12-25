#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_tensor_initializer.hpp>

/**
 * @file nested_list.hpp
 * @brief Helpers that turn `{{1, 2}, {3, 4}}` into a shape plus flat values.
 */

namespace cognitive::detail {
    /// Tag: construct a tensor from flat values already in logical order.
    struct flat_tag {};

    /// Tag: allocate storage without initialising the elements.
    struct uninitialized_tag {};

    /**
     * @brief `nested_list_t<T, 1>` = `initializer_list<T>`,
     *        `nested_list_t<T, 2>` = `initializer_list<initializer_list<T>>`, ...
     *
     * Using a concrete alias (instead of deducing the element type) is what
     * lets a braced list such as `{{1, 2}, {3, 4}}` bind to a constructor.
     */
    template<typename T, std::size_t Rank>
    struct nested_list {
        using type = std::initializer_list<typename nested_list<T, Rank - 1>::type>;
    };

    template<typename T>
    struct nested_list<T, 0> {
        using type = T;
    };

    template<typename T, std::size_t Rank>
    using nested_list_t = typename nested_list<T, Rank>::type;

    /// Nesting depth of an initializer_list type (0 for a plain scalar).
    template<typename X>
    inline constexpr std::size_t list_rank_v = 0;

    template<typename E>
    inline constexpr std::size_t list_rank_v<std::initializer_list<E>> =
        1 + list_rank_v<E>;

    /// Shape and values (logical row-major order) extracted from a nested list.
    /// Values live in a plain array rather than std::vector<T> because
    /// std::vector<bool> is bit-packed and cannot be viewed as a span.
    template<typename T>
    struct flat_list {
        shape_t shape;
        std::unique_ptr<T[]> values;
        std::size_t count = 0;
    };

    /// Reads the extent of each level from the first element of that level.
    template<typename T, typename E>
        requires properties::tensor_initializer<T, E>
    void infer_shape(std::initializer_list<E> list, shape_t& shape) {
        shape.push_back(list.size());

        if constexpr (!std::is_same_v<E, T>) {
            if (list.size() > 0) {
                infer_shape<T>(*list.begin(), shape);
            } else {
                // `{}` at this level: the deeper dimensions exist but are empty.
                shape.insert(shape.end(), list_rank_v<E>, 0);
            }
        }
    }

    /// Copies values in order and rejects ragged lists such as `{{1, 2}, {3}}`.
    template<typename T, typename E>
        requires properties::tensor_initializer<T, E>
    void collect_values(std::initializer_list<E> list,
                        const shape_t& shape,
                        std::size_t depth,
                        T*& cursor) {
        if (list.size() != shape[depth]) {
            log::raise<log::code::ragged_list>("tensor()", shape[depth], depth, list.size());
        }

        for (const E& element : list) {
            if constexpr (std::is_same_v<E, T>) {
                *cursor++ = element;
            } else {
                collect_values<T>(element, shape, depth + 1, cursor);
            }
        }
    }

    template<typename T, typename E>
        requires properties::tensor_initializer<T, E>
    flat_list<T> flatten(std::initializer_list<E> list) {
        flat_list<T> result;
        infer_shape<T>(list, result.shape);

        result.count = 1;
        for (std::size_t extent : result.shape) result.count *= extent;
        result.values.reset(new T[result.count]);

        T* cursor = result.values.get();
        collect_values<T>(list, result.shape, 0, cursor);
        return result;
    }
}
