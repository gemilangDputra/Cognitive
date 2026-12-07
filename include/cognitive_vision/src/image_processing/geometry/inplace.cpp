// In-place forms of the `geometry` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/geometry/flip.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image_processing/geometry/translate.hpp>

namespace cognitive::vision::geometry {
    image& rotate_inplace(image& img, double degrees, interpolation method, border_mode border, float border_value) { return detail::store(img, rotate(img, degrees, false, method, border, border_value)); }
    image& translate_inplace(image& img, double dx, double dy, interpolation method, border_mode border, float border_value) { return detail::store(img, translate(img, dx, dy, method, border, border_value)); }
    image& flip_horizontal_inplace(image& img) { return detail::store(img, flip_horizontal(img)); }
    image& flip_vertical_inplace(image& img) { return detail::store(img, flip_vertical(img)); }
}
