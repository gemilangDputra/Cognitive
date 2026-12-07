// In-place forms of the `edge` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/edge/derivative.hpp>

namespace cognitive::vision::edge {
    image& sobel_x_inplace(image& img, border_mode border) { return detail::store(img, sobel_x(img, border)); }
    image& sobel_y_inplace(image& img, border_mode border) { return detail::store(img, sobel_y(img, border)); }
    image& scharr_x_inplace(image& img, border_mode border) { return detail::store(img, scharr_x(img, border)); }
    image& scharr_y_inplace(image& img, border_mode border) { return detail::store(img, scharr_y(img, border)); }
    image& sobel_inplace(image& img, border_mode border) { return detail::store(img, sobel(img, border)); }
    image& scharr_inplace(image& img, border_mode border) { return detail::store(img, scharr(img, border)); }
    image& laplacian_inplace(image& img, border_mode border) { return detail::store(img, laplacian(img, border)); }
    image& laplacian_inplace(image& img, laplacian_kernel kind, border_mode border) { return detail::store(img, laplacian(img, kind, border)); }
    image& laplacian_of_gaussian_inplace(image& img, std::size_t ksize, double sigma, border_mode border) { return detail::store(img, laplacian_of_gaussian(img, ksize, sigma, border)); }
}
