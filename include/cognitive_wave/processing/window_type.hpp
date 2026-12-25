#pragma once

#include <cognitive_wave/module.hpp>

/**
 * @file processing/window_type.hpp
 * @brief The window functions known to `window()` (symmetric form).
 */

namespace cognitive::wave {
    enum class window_type { rectangular, hann, hamming, blackman, bartlett };
}
