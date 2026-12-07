#pragma once

#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/edge/laplacian_kernel.hpp
 * @brief Which Laplacian kernel to use: `laplacian_kernel`. (The enum alone: it needs no `image`.)
 */

namespace cognitive::vision::edge {
    enum class laplacian_kernel {
        four_neighbour,    ///< [0 1 0; 1 -4 1; 0 1 0]: the default
        eight_neighbour    ///< [1 1 1; 1 -8 1; 1 1 1]: also responds to diagonal detail
    };
}
