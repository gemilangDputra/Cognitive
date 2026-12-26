#pragma once

/**
 * @file data/sample.hpp
 * @brief One training example: `data::sample`.
 */

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::data {
    /// One training example. `columns`: `input` {features, 1}, `target` {classes, 1}.
    /// `batch_first`: `input` {features...} (no batch dimension), `target` {classes}.
    template<class T>
    struct sample {
        tensor<T> input;
        tensor<T> target;
    };
}
