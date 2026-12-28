#pragma once

/**
 * @file opencl/image_processing.hpp
 * @brief The image operations on `vision::cl_image`: overloads of the CPU ones, computed on the device.
 *
 * Parameters, borders and errors are those of the CPU functions; see the headers in image_processing/.
 * Rounding can differ in the last bits. Not on the device yet: canny, harris, hough, kmeans, color_range,
 * mask, pad, crop, flip, rotate, translate and the in-place forms (`download()` first; rotate and translate
 * can be done with `warp_affine`).
 */

#include <cognitive_vision/opencl/image.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>
#include <cognitive_vision/image_processing/segmentation/hsv_range.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold_type.hpp>

#include <cstdint>
#include <vector>

namespace cognitive::vision {
    cl_image pad(const cl_image& img, std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
                 border_mode mode = border_mode::constant, float value = 0.0f);
    cl_image pad(const cl_image& img, std::size_t amount, border_mode mode = border_mode::constant,
                 float value = 0.0f);
}

namespace cognitive::vision::color {
    cl_image to_grayscale(const cl_image& img);
    cl_image gray_to_rgb(const cl_image& img);
    cl_image rgb_to_hsv(const cl_image& img);
    cl_image hsv_to_rgb(const cl_image& img);
    cl_image invert(const cl_image& img);
    cl_image adjust_brightness_contrast(const cl_image& img, float contrast = 1.0f, float brightness = 0.0f);
    cl_image clamp_pixels(const cl_image& img, float low = 0.0f, float high = 255.0f);
    cl_image& rgb_to_hsv_inplace(cl_image& img);
    cl_image& hsv_to_rgb_inplace(cl_image& img);
    cl_image& invert_inplace(cl_image& img);
    cl_image& adjust_brightness_contrast_inplace(cl_image& img, float contrast = 1.0f, float brightness = 0.0f);
    cl_image& clamp_pixels_inplace(cl_image& img, float low = 0.0f, float high = 255.0f);
}

namespace cognitive::vision::filter {
    cl_image filter_2d(const cl_image& img, const tensor<float>& kernel, border_mode border = border_mode::reflect,
                       float border_value = 0.0f);
    cl_image filter_separable(const cl_image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y,
                              border_mode border = border_mode::reflect, float border_value = 0.0f);
    cl_image box_blur(const cl_image& img, std::size_t ksize, border_mode border = border_mode::reflect);
    cl_image gaussian_blur(const cl_image& img, std::size_t ksize, double sigma = 0.0,
                           border_mode border = border_mode::reflect);
    /// Any odd `ksize`, as on the CPU. The cost grows with ksize^2 per sample.
    cl_image median_blur(const cl_image& img, std::size_t ksize);
    cl_image bilateral_filter(const cl_image& img, std::size_t diameter = 5, double sigma_color = 50.0,
                              double sigma_space = 50.0, border_mode border = border_mode::reflect);
    cl_image& box_blur_inplace(cl_image& img, std::size_t ksize, border_mode border = border_mode::reflect);
    cl_image& gaussian_blur_inplace(cl_image& img, std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect);
    cl_image& median_blur_inplace(cl_image& img, std::size_t ksize);
    cl_image& bilateral_filter_inplace(cl_image& img, std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect);
    cl_image& filter_2d_inplace(cl_image& img, const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f);
    cl_image& filter_separable_inplace(cl_image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f);
}

namespace cognitive::vision::edge {
    cl_image sobel_x(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image sobel_y(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image scharr_x(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image scharr_y(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image laplacian(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image laplacian(const cl_image& img, laplacian_kernel kind, border_mode border = border_mode::reflect);
    cl_image laplacian_of_gaussian(const cl_image& img, std::size_t ksize = 0, double sigma = 1.4,
                                   border_mode border = border_mode::reflect);
    cl_image gradient_magnitude(const cl_image& gx, const cl_image& gy);
    cl_image gradient_direction(const cl_image& gx, const cl_image& gy);
    /// Gradient and thinning on the device; the hysteresis runs on the host.
    cl_image canny(const cl_image& img, double low_threshold, double high_threshold, bool l2_gradient = false);
    cl_image sobel(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image scharr(const cl_image& img, border_mode border = border_mode::reflect);
    cl_image& sobel_x_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& sobel_y_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& scharr_x_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& scharr_y_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& sobel_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& scharr_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& laplacian_inplace(cl_image& img, border_mode border = border_mode::reflect);
    cl_image& laplacian_inplace(cl_image& img, laplacian_kernel kind, border_mode border = border_mode::reflect);
    cl_image& laplacian_of_gaussian_inplace(cl_image& img, std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect);
}

namespace cognitive::vision::morphology {
    cl_image erode(const cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image dilate(const cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image morphology_open(const cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image morphology_close(const cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image& erode_inplace(cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image& dilate_inplace(cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image& morphology_open_inplace(cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    cl_image& morphology_close_inplace(cl_image& img, std::size_t ksize = 3, std::size_t iterations = 1);
}

namespace cognitive::vision::segmentation {
    cl_image threshold(const cl_image& img, double thresh, double max_value = 255.0,
                       threshold_type type = threshold_type::binary);
    /// The histogram is counted on the device; only its 256 bins come back.
    double otsu_threshold(const cl_image& gray);
    cl_image in_range(const cl_image& img, const std::vector<float>& lower, const std::vector<float>& upper);
    cl_image segment_hsv(const cl_image& rgb, const hsv_range& range);
    cl_image apply_mask(const cl_image& img, const cl_image& mask);
    cl_image& threshold_inplace(cl_image& img, double thresh, double max_value = 255.0, threshold_type type = threshold_type::binary);
    cl_image& apply_mask_inplace(cl_image& img, const cl_image& mask);
}

namespace cognitive::vision::feature {
    cl_image harris_response(const cl_image& img, std::size_t block_size = 3, double k = 0.04,
                             border_mode border = border_mode::reflect);
    cl_image shi_tomasi_response(const cl_image& img, std::size_t block_size = 3,
                                 border_mode border = border_mode::reflect);
    /// The response on the device, the corners picked from it on the host.
    std::vector<corner> harris_corners(const cl_image& img, const corner_params& params = {});
    std::vector<corner> shi_tomasi_corners(const cl_image& img, const corner_params& params = {});

    /// Votes on the device, peaks on the host. Without cl_khr_fp64 the CPU functions run on a copy.
    std::vector<hough_line> hough_lines(const cl_image& edges, const hough_line_params& params = {});
    std::vector<line_segment> hough_segments(const cl_image& edges, const hough_segment_params& params = {});
    std::vector<circle> hough_circles(const cl_image& img, std::size_t min_radius, std::size_t max_radius,
                                      const hough_circle_params& params = {});
}

namespace cognitive::vision::segmentation {
    /// `kmeans_result` with the picture on the device. Labels and centres are host tensors.
    struct cl_kmeans_result {
        cl_image segmented;
        tensor<std::int64_t> labels;
        tensor<float> centers;
    };
    /// Distances and labels on the device, seeding and centre means on the host: the CPU result for a seed.
    cl_kmeans_result kmeans_segment(const cl_image& img, std::size_t clusters, std::size_t iterations = 20,
                                    std::uint32_t seed = 0);
}

namespace cognitive::vision::geometry {
    cl_image crop(const cl_image& img, std::size_t y, std::size_t x, std::size_t height, std::size_t width);
    cl_image flip_horizontal(const cl_image& img);
    cl_image flip_vertical(const cl_image& img);
    cl_image rotate(const cl_image& img, double degrees, bool expand = false,
                    interpolation method = interpolation::bilinear, border_mode border = border_mode::constant,
                    float border_value = 0.0f);
    cl_image rotate90(const cl_image& img, int quarter_turns = 1);
    cl_image translate(const cl_image& img, double dx, double dy, interpolation method = interpolation::bilinear,
                       border_mode border = border_mode::constant, float border_value = 0.0f);
    cl_image resize(const cl_image& img, std::size_t height, std::size_t width,
                    interpolation method = interpolation::bilinear);
    cl_image scale(const cl_image& img, double fx, double fy, interpolation method = interpolation::bilinear);
    cl_image scale(const cl_image& img, double factor, interpolation method = interpolation::bilinear);
    cl_image warp_affine(const cl_image& img, const tensor<double>& matrix, std::size_t out_height,
                         std::size_t out_width, interpolation method = interpolation::bilinear,
                         border_mode border = border_mode::constant, float border_value = 0.0f);
    cl_image warp_perspective(const cl_image& img, const tensor<double>& matrix, std::size_t out_height,
                              std::size_t out_width, interpolation method = interpolation::bilinear,
                              border_mode border = border_mode::constant, float border_value = 0.0f);
    cl_image& flip_horizontal_inplace(cl_image& img);
    cl_image& flip_vertical_inplace(cl_image& img);
    cl_image& rotate_inplace(cl_image& img, double degrees, interpolation method = interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
    cl_image& translate_inplace(cl_image& img, double dx, double dy, interpolation method = interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
}
#endif
