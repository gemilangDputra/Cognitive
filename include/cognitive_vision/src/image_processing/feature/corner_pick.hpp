#pragma once

// Private: thinning a corner response to a list of corners, on the host for both devices.

#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>

namespace cognitive::vision::detail {
    std::vector<feature::corner> pick_corners(const image& response, const feature::corner_params& params,
                                              const char* where);
}
