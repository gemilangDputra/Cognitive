#pragma once

/**
 * @file device/kind.hpp
 * @brief `device::kind`: where a tensor's memory lives.
 *
 * Preparation for accelerator support. Tensors are always on `cpu` for now.
 */

#include <string_view>

namespace cognitive::device {
    enum class kind {
        cpu,
        opencl,   ///< not implemented
        cuda      ///< not implemented
    };

    constexpr std::string_view to_string(kind k) noexcept {
        switch (k) {
            case kind::cpu:    return "cpu";
            case kind::opencl: return "opencl";
            case kind::cuda:   return "cuda";
        }
        return "unknown";
    }
}
