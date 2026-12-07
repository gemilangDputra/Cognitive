// In-place forms of the `color` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/color/intensity.hpp>

namespace cognitive::vision::color {
    image& rgb_to_hsv_inplace(image& img) { return detail::store(img, rgb_to_hsv(img)); }
    image& hsv_to_rgb_inplace(image& img) { return detail::store(img, hsv_to_rgb(img)); }
}
