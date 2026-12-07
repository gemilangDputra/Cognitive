// In-place forms of the `segmentation` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/segmentation/mask.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>

namespace cognitive::vision::segmentation {
    image& apply_mask_inplace(image& img, const image& mask) { return detail::store(img, apply_mask(img, mask)); }
}
