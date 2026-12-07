// Member functions of vision::image for the family `feature`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>

namespace cognitive::vision {
    image image::harris_response(std::size_t block_size, double k, border_mode border) const { return feature::harris_response(*this, block_size, k, border); }
    image image::shi_tomasi_response(std::size_t block_size, border_mode border) const { return feature::shi_tomasi_response(*this, block_size, border); }
    std::vector<feature::corner> image::harris_corners(const feature::corner_params& params) const { return feature::harris_corners(*this, params); }
    std::vector<feature::corner> image::shi_tomasi_corners(const feature::corner_params& params) const { return feature::shi_tomasi_corners(*this, params); }
    std::vector<feature::hough_line> image::hough_lines(const feature::hough_line_params& params) const { return feature::hough_lines(*this, params); }
    std::vector<feature::line_segment> image::hough_segments(const feature::hough_segment_params& params) const { return feature::hough_segments(*this, params); }
    std::vector<feature::circle> image::hough_circles(std::size_t min_radius, std::size_t max_radius, const feature::hough_circle_params& params) const { return feature::hough_circles(*this, min_radius, max_radius, params); }
}
