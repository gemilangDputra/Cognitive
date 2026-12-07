// Member functions of vision::image for the family `filter`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>

namespace cognitive::vision {
    image image::filter_2d(const tensor<float>& kernel, border_mode border, float border_value) const { return filter::filter_2d(*this, kernel, border, border_value); }
    image image::filter_separable(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) const { return filter::filter_separable(*this, kernel_x, kernel_y, border, border_value); }
    image image::box_blur(std::size_t ksize, border_mode border) const { return filter::box_blur(*this, ksize, border); }
    image image::gaussian_blur(std::size_t ksize, double sigma, border_mode border) const { return filter::gaussian_blur(*this, ksize, sigma, border); }
    image image::median_blur(std::size_t ksize) const { return filter::median_blur(*this, ksize); }
    image image::bilateral_filter(std::size_t diameter, double sigma_color, double sigma_space, border_mode border) const { return filter::bilateral_filter(*this, diameter, sigma_color, sigma_space, border); }
    image& image::filter_2d_inplace(const tensor<float>& kernel, border_mode border, float border_value) { return filter::filter_2d_inplace(*this, kernel, border, border_value); }
    image& image::filter_separable_inplace(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) { return filter::filter_separable_inplace(*this, kernel_x, kernel_y, border, border_value); }
    image& image::box_blur_inplace(std::size_t ksize, border_mode border) { return filter::box_blur_inplace(*this, ksize, border); }
    image& image::gaussian_blur_inplace(std::size_t ksize, double sigma, border_mode border) { return filter::gaussian_blur_inplace(*this, ksize, sigma, border); }
    image& image::median_blur_inplace(std::size_t ksize) { return filter::median_blur_inplace(*this, ksize); }
    image& image::bilateral_filter_inplace(std::size_t diameter, double sigma_color, double sigma_space, border_mode border) { return filter::bilateral_filter_inplace(*this, diameter, sigma_color, sigma_space, border); }
}
