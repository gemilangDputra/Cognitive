#pragma once

#include <cstddef>
#include <vector>

/**
 * @file definition.hpp
 * @brief Vocabulary type and forward declarations shared by every module.
 */

namespace cognitive {
    /// Extent (or stride) of every dimension, outermost dimension first.
    using shape_t = std::vector<std::size_t>;

    template<typename T>
    class tensor;

    namespace autograd {
        template<typename T>
        class node;
    }
}
