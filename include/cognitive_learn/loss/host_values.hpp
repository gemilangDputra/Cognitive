#pragma once

/**
 * @file loss/host_values.hpp
 * @brief The elements of a tensor as a host vector, whatever device it is on.
 *
 * For the checks and index handling that run on the CPU. On OpenCL this waits for the device and copies.
 */

#include <vector>

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/token_id.hpp>    // read_flat

namespace cognitive::learn::loss::detail {
    template<typename T, device::kind D>
    std::vector<T> host_values(const tensor<T, D>& t) {
        if constexpr (D == device::kind::cpu) {
            return text::read_flat(t);
        } else {
            return text::read_flat(t.to_host());
        }
    }
}
