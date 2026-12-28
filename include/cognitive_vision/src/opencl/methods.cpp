// Member functions of vision::cl_image: each forwards to the free function, as vision::image does.

#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision {
    cl_image cl_image::clone() const { return from_tensor(data()); }

    cl_image cl_image::pad(std::size_t top, std::size_t bottom, std::size_t left, std::size_t right, border_mode mode,
                           float value) const {
        return cognitive::vision::pad(*this, top, bottom, left, right, mode, value);
    }
    cl_image cl_image::pad(std::size_t amount, border_mode mode, float value) const {
        return cognitive::vision::pad(*this, amount, mode, value);
    }

    cl_image cl_image::to_grayscale() const { return color::to_grayscale(*this); }
    cl_image cl_image::gray_to_rgb() const { return color::gray_to_rgb(*this); }
    cl_image cl_image::rgb_to_hsv() const { return color::rgb_to_hsv(*this); }
    cl_image cl_image::hsv_to_rgb() const { return color::hsv_to_rgb(*this); }
    cl_image cl_image::invert() const { return color::invert(*this); }
    cl_image cl_image::adjust_brightness_contrast(float contrast, float brightness) const { return color::adjust_brightness_contrast(*this, contrast, brightness); }
    cl_image cl_image::clamp_pixels(float low, float high) const { return color::clamp_pixels(*this, low, high); }
    cl_image& cl_image::rgb_to_hsv_inplace() { return color::rgb_to_hsv_inplace(*this); }
    cl_image& cl_image::hsv_to_rgb_inplace() { return color::hsv_to_rgb_inplace(*this); }
    cl_image& cl_image::invert_inplace() { return color::invert_inplace(*this); }
    cl_image& cl_image::adjust_brightness_contrast_inplace(float contrast, float brightness) { return color::adjust_brightness_contrast_inplace(*this, contrast, brightness); }
    cl_image& cl_image::clamp_pixels_inplace(float low, float high) { return color::clamp_pixels_inplace(*this, low, high); }

    cl_image cl_image::resize(std::size_t height, std::size_t width, geometry::interpolation method) const { return geometry::resize(*this, height, width, method); }
    cl_image cl_image::scale(double fx, double fy, geometry::interpolation method) const { return geometry::scale(*this, fx, fy, method); }
    cl_image cl_image::scale(double factor, geometry::interpolation method) const { return geometry::scale(*this, factor, method); }
    cl_image cl_image::rotate(double degrees, bool expand, geometry::interpolation method, border_mode border, float border_value) const { return geometry::rotate(*this, degrees, expand, method, border, border_value); }
    cl_image cl_image::rotate90(int quarter_turns) const { return geometry::rotate90(*this, quarter_turns); }
    cl_image cl_image::translate(double dx, double dy, geometry::interpolation method, border_mode border, float border_value) const { return geometry::translate(*this, dx, dy, method, border, border_value); }
    cl_image cl_image::flip_horizontal() const { return geometry::flip_horizontal(*this); }
    cl_image cl_image::flip_vertical() const { return geometry::flip_vertical(*this); }
    cl_image cl_image::crop(std::size_t y, std::size_t x, std::size_t height, std::size_t width) const { return geometry::crop(*this, y, x, height, width); }
    cl_image cl_image::warp_affine(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method, border_mode border, float border_value) const { return geometry::warp_affine(*this, matrix, out_height, out_width, method, border, border_value); }
    cl_image cl_image::warp_perspective(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method, border_mode border, float border_value) const { return geometry::warp_perspective(*this, matrix, out_height, out_width, method, border, border_value); }
    cl_image& cl_image::rotate_inplace(double degrees, geometry::interpolation method, border_mode border, float border_value) { return geometry::rotate_inplace(*this, degrees, method, border, border_value); }
    cl_image& cl_image::translate_inplace(double dx, double dy, geometry::interpolation method, border_mode border, float border_value) { return geometry::translate_inplace(*this, dx, dy, method, border, border_value); }
    cl_image& cl_image::flip_horizontal_inplace() { return geometry::flip_horizontal_inplace(*this); }
    cl_image& cl_image::flip_vertical_inplace() { return geometry::flip_vertical_inplace(*this); }

    cl_image cl_image::filter_2d(const tensor<float>& kernel, border_mode border, float border_value) const { return filter::filter_2d(*this, kernel, border, border_value); }
    cl_image cl_image::filter_separable(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) const { return filter::filter_separable(*this, kernel_x, kernel_y, border, border_value); }
    cl_image cl_image::box_blur(std::size_t ksize, border_mode border) const { return filter::box_blur(*this, ksize, border); }
    cl_image cl_image::gaussian_blur(std::size_t ksize, double sigma, border_mode border) const { return filter::gaussian_blur(*this, ksize, sigma, border); }
    cl_image cl_image::median_blur(std::size_t ksize) const { return filter::median_blur(*this, ksize); }
    cl_image cl_image::bilateral_filter(std::size_t diameter, double sigma_color, double sigma_space, border_mode border) const { return filter::bilateral_filter(*this, diameter, sigma_color, sigma_space, border); }
    cl_image& cl_image::filter_2d_inplace(const tensor<float>& kernel, border_mode border, float border_value) { return filter::filter_2d_inplace(*this, kernel, border, border_value); }
    cl_image& cl_image::filter_separable_inplace(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) { return filter::filter_separable_inplace(*this, kernel_x, kernel_y, border, border_value); }
    cl_image& cl_image::box_blur_inplace(std::size_t ksize, border_mode border) { return filter::box_blur_inplace(*this, ksize, border); }
    cl_image& cl_image::gaussian_blur_inplace(std::size_t ksize, double sigma, border_mode border) { return filter::gaussian_blur_inplace(*this, ksize, sigma, border); }
    cl_image& cl_image::median_blur_inplace(std::size_t ksize) { return filter::median_blur_inplace(*this, ksize); }
    cl_image& cl_image::bilateral_filter_inplace(std::size_t diameter, double sigma_color, double sigma_space, border_mode border) { return filter::bilateral_filter_inplace(*this, diameter, sigma_color, sigma_space, border); }

    cl_image cl_image::sobel_x(border_mode border) const { return edge::sobel_x(*this, border); }
    cl_image cl_image::sobel_y(border_mode border) const { return edge::sobel_y(*this, border); }
    cl_image cl_image::scharr_x(border_mode border) const { return edge::scharr_x(*this, border); }
    cl_image cl_image::scharr_y(border_mode border) const { return edge::scharr_y(*this, border); }
    cl_image cl_image::sobel(border_mode border) const { return edge::sobel(*this, border); }
    cl_image cl_image::scharr(border_mode border) const { return edge::scharr(*this, border); }
    cl_image cl_image::laplacian(border_mode border) const { return edge::laplacian(*this, border); }
    cl_image cl_image::laplacian(edge::laplacian_kernel kind, border_mode border) const { return edge::laplacian(*this, kind, border); }
    cl_image cl_image::laplacian_of_gaussian(std::size_t ksize, double sigma, border_mode border) const { return edge::laplacian_of_gaussian(*this, ksize, sigma, border); }
    cl_image& cl_image::sobel_x_inplace(border_mode border) { return edge::sobel_x_inplace(*this, border); }
    cl_image& cl_image::sobel_y_inplace(border_mode border) { return edge::sobel_y_inplace(*this, border); }
    cl_image& cl_image::scharr_x_inplace(border_mode border) { return edge::scharr_x_inplace(*this, border); }
    cl_image& cl_image::scharr_y_inplace(border_mode border) { return edge::scharr_y_inplace(*this, border); }
    cl_image& cl_image::sobel_inplace(border_mode border) { return edge::sobel_inplace(*this, border); }
    cl_image& cl_image::scharr_inplace(border_mode border) { return edge::scharr_inplace(*this, border); }
    cl_image& cl_image::laplacian_inplace(border_mode border) { return edge::laplacian_inplace(*this, border); }
    cl_image& cl_image::laplacian_inplace(edge::laplacian_kernel kind, border_mode border) { return edge::laplacian_inplace(*this, kind, border); }
    cl_image& cl_image::laplacian_of_gaussian_inplace(std::size_t ksize, double sigma, border_mode border) { return edge::laplacian_of_gaussian_inplace(*this, ksize, sigma, border); }

    cl_image cl_image::threshold(double thresh, double max_value, segmentation::threshold_type type) const { return segmentation::threshold(*this, thresh, max_value, type); }
    double cl_image::otsu_threshold() const { return segmentation::otsu_threshold(*this); }
    cl_image cl_image::in_range(const std::vector<float>& lower, const std::vector<float>& upper) const { return segmentation::in_range(*this, lower, upper); }
    cl_image cl_image::segment_hsv(const segmentation::hsv_range& range) const { return segmentation::segment_hsv(*this, range); }
    cl_image cl_image::apply_mask(const cl_image& mask) const { return segmentation::apply_mask(*this, mask); }
    cl_image& cl_image::threshold_inplace(double thresh, double max_value, segmentation::threshold_type type) { return segmentation::threshold_inplace(*this, thresh, max_value, type); }
    cl_image& cl_image::apply_mask_inplace(const cl_image& mask) { return segmentation::apply_mask_inplace(*this, mask); }

    cl_image cl_image::erode(std::size_t ksize, std::size_t iterations) const { return morphology::erode(*this, ksize, iterations); }
    cl_image cl_image::dilate(std::size_t ksize, std::size_t iterations) const { return morphology::dilate(*this, ksize, iterations); }
    cl_image cl_image::morphology_open(std::size_t ksize, std::size_t iterations) const { return morphology::morphology_open(*this, ksize, iterations); }
    cl_image cl_image::morphology_close(std::size_t ksize, std::size_t iterations) const { return morphology::morphology_close(*this, ksize, iterations); }
    cl_image& cl_image::erode_inplace(std::size_t ksize, std::size_t iterations) { return morphology::erode_inplace(*this, ksize, iterations); }
    cl_image& cl_image::dilate_inplace(std::size_t ksize, std::size_t iterations) { return morphology::dilate_inplace(*this, ksize, iterations); }
    cl_image& cl_image::morphology_open_inplace(std::size_t ksize, std::size_t iterations) { return morphology::morphology_open_inplace(*this, ksize, iterations); }
    cl_image& cl_image::morphology_close_inplace(std::size_t ksize, std::size_t iterations) { return morphology::morphology_close_inplace(*this, ksize, iterations); }

    cl_image cl_image::canny(double low_threshold, double high_threshold, bool l2_gradient) const { return edge::canny(*this, low_threshold, high_threshold, l2_gradient); }

    cl_image cl_image::harris_response(std::size_t block_size, double k, border_mode border) const { return feature::harris_response(*this, block_size, k, border); }
    cl_image cl_image::shi_tomasi_response(std::size_t block_size, border_mode border) const { return feature::shi_tomasi_response(*this, block_size, border); }
    std::vector<feature::corner> cl_image::harris_corners(const feature::corner_params& params) const { return feature::harris_corners(*this, params); }
    std::vector<feature::corner> cl_image::shi_tomasi_corners(const feature::corner_params& params) const { return feature::shi_tomasi_corners(*this, params); }
    std::vector<feature::hough_line> cl_image::hough_lines(const feature::hough_line_params& params) const { return feature::hough_lines(*this, params); }
    std::vector<feature::line_segment> cl_image::hough_segments(const feature::hough_segment_params& params) const { return feature::hough_segments(*this, params); }
    std::vector<feature::circle> cl_image::hough_circles(std::size_t min_radius, std::size_t max_radius, const feature::hough_circle_params& params) const { return feature::hough_circles(*this, min_radius, max_radius, params); }
}
#endif
