#pragma once

/**
 * @file data/mini_batch.hpp
 * @brief Several samples stacked: `data::mini_batch`.
 */

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::data {
    /// Several samples stacked. `columns`: `input` {features, n}, `target` {classes, n}.
    /// `batch_first`: `input` {n, features...}, `target` {n, classes}.
    template<class T>
    struct mini_batch {
        tensor<T> input;
        tensor<T> target;
    };
}
