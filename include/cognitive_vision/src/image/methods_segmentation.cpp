// Member functions of vision::image for the family `segmentation`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>
#include <cognitive_vision/image_processing/segmentation/color_range.hpp>
#include <cognitive_vision/image_processing/segmentation/mask.hpp>

namespace cognitive::vision {
    image image::threshold(double thresh, double max_value, segmentation::threshold_type type) const { return segmentation::threshold(*this, thresh, max_value, type); }
    double image::otsu_threshold() const { return segmentation::otsu_threshold(*this); }
    image image::in_range(const std::vector<float>& lower, const std::vector<float>& upper) const { return segmentation::in_range(*this, lower, upper); }
    image image::segment_hsv(const segmentation::hsv_range& range) const { return segmentation::segment_hsv(*this, range); }
    image image::apply_mask(const image& mask) const { return segmentation::apply_mask(*this, mask); }
    image& image::threshold_inplace(double thresh, double max_value, segmentation::threshold_type type) { return segmentation::threshold_inplace(*this, thresh, max_value, type); }
    image& image::apply_mask_inplace(const image& mask) { return segmentation::apply_mask_inplace(*this, mask); }
}
