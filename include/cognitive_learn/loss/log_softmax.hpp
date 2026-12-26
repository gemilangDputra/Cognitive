#pragma once

/**
 * @file loss/log_softmax.hpp
 * @brief Stable log-softmax shared by the losses that take raw scores.
 */

#include <cstddef>

#include <cognitive/ops/extrema.hpp>            // max(dim, keepdim)
#include <cognitive/ops/reduce.hpp>             // sum(dim, keepdim)
#include <cognitive/ops/unary_math.hpp>         // exp(), log()
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss::detail {
    template<typename T>
    tensor<T> log_softmax(const tensor<T>& logits, std::ptrdiff_t dim) {
        const tensor<T> shifted = logits - logits.max(dim, true);
        return shifted - shifted.exp().sum(dim, true).log();
    }
}
