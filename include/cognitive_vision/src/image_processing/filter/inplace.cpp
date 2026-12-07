// In-place forms of the `filter` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>

namespace cognitive::vision::filter {
    image& filter_2d_inplace(image& img, const tensor<float>& kernel, border_mode border, float border_value) { return detail::store(img, filter_2d(img, kernel, border, border_value)); }
    image& filter_separable_inplace(image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) { return detail::store(img, filter_separable(img, kernel_x, kernel_y, border, border_value)); }
    image& box_blur_inplace(image& img, std::size_t ksize, border_mode border) { return detail::store(img, box_blur(img, ksize, border)); }
    image& gaussian_blur_inplace(image& img, std::size_t ksize, double sigma, border_mode border) { return detail::store(img, gaussian_blur(img, ksize, sigma, border)); }
    image& median_blur_inplace(image& img, std::size_t ksize) { return detail::store(img, median_blur(img, ksize)); }
    image& bilateral_filter_inplace(image& img, std::size_t diameter, double sigma_color, double sigma_space, border_mode border) { return detail::store(img, bilateral_filter(img, diameter, sigma_color, sigma_space, border)); }
}
