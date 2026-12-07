#pragma once

// Private to the filter sources: a window of a padded image as a view.

#include <cstddef>

#include <cognitive/tensor/core.hpp>

namespace cognitive::vision::detail {
    /// The (height, width) window of `padded` whose top-left corner is (dy, dx): a view, nothing is copied.
    inline tensor<float> window(const tensor<float>& padded, std::size_t dy, std::size_t dx, std::size_t h, std::size_t w) {
        return padded.slice(0, dy, dy + h).slice(1, dx, dx + w);
    }
}
