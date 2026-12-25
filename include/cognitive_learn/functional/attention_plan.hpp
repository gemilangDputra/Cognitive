#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/activation/softmax.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/functional/positional.hpp>

/**
 * @file attention_plan.hpp
 * @brief Option and result types of functional/attention.hpp.
 */

namespace cognitive::learn::functional {
    struct attention_options {
        bool causal = false;
        double dropout = 0.0;      ///< dropout on the attention weights
        bool training = true;      ///< dropout only acts while training
    };

    struct multi_head_options {
        attention_options attention{};
        bool rotary = false;               ///< RoPE on the query and key of every head
        std::size_t rotary_offset = 0;     ///< position of the first step
    };
}
