// Member functions of vision::image for the family `edge`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>

namespace cognitive::vision {
    image image::sobel_x(border_mode border) const { return edge::sobel_x(*this, border); }
    image image::sobel_y(border_mode border) const { return edge::sobel_y(*this, border); }
    image image::scharr_x(border_mode border) const { return edge::scharr_x(*this, border); }
    image image::scharr_y(border_mode border) const { return edge::scharr_y(*this, border); }
    image image::sobel(border_mode border) const { return edge::sobel(*this, border); }
    image image::scharr(border_mode border) const { return edge::scharr(*this, border); }
    image image::laplacian(border_mode border) const { return edge::laplacian(*this, border); }
    image image::laplacian(edge::laplacian_kernel kind, border_mode border) const { return edge::laplacian(*this, kind, border); }
    image image::laplacian_of_gaussian(std::size_t ksize, double sigma, border_mode border) const { return edge::laplacian_of_gaussian(*this, ksize, sigma, border); }
    image image::canny(double low_threshold, double high_threshold, bool l2_gradient) const { return edge::canny(*this, low_threshold, high_threshold, l2_gradient); }
    image& image::sobel_x_inplace(border_mode border) { return edge::sobel_x_inplace(*this, border); }
    image& image::sobel_y_inplace(border_mode border) { return edge::sobel_y_inplace(*this, border); }
    image& image::scharr_x_inplace(border_mode border) { return edge::scharr_x_inplace(*this, border); }
    image& image::scharr_y_inplace(border_mode border) { return edge::scharr_y_inplace(*this, border); }
    image& image::sobel_inplace(border_mode border) { return edge::sobel_inplace(*this, border); }
    image& image::scharr_inplace(border_mode border) { return edge::scharr_inplace(*this, border); }
    image& image::laplacian_inplace(border_mode border) { return edge::laplacian_inplace(*this, border); }
    image& image::laplacian_inplace(edge::laplacian_kernel kind, border_mode border) { return edge::laplacian_inplace(*this, kind, border); }
    image& image::laplacian_of_gaussian_inplace(std::size_t ksize, double sigma, border_mode border) { return edge::laplacian_of_gaussian_inplace(*this, ksize, sigma, border); }
}
