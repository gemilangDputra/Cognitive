#pragma once

/**
 * @file opencl/image.hpp
 * @brief `vision::cl_image`: a picture in OpenCL device memory.
 *
 *     vision::cl_image gpu(img);                                   // upload
 *     auto edges = vision::edge::sobel(vision::filter::gaussian_blur(gpu, 5, 1.2));
 *     vision::image out = edges.download();
 *
 * The same layout and scale as `vision::image`: (height, width, channels), float, 0 to 255. The operations
 * (opencl/image_processing.hpp) are overloads of the CPU ones. They carry no autograd.
 * Needs -DCOGNITIVE_USE_OPENCL=ON; without it this header is empty.
 */

#include <cognitive/config.hpp>
#include <cognitive_vision/module.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive_vision/image/image.hpp>

#include <cstddef>
#include <memory>

namespace cognitive::vision::detail {
    /// Where the program that uses the library expects `vision.cl` (see `opencl_kernel_dir`).
    bool set_opencl_kernel_dir(const char* directory);
#ifdef COGNITIVE_VISION_OPENCL_KERNEL_DIR
    inline const bool opencl_kernel_dir = set_opencl_kernel_dir(COGNITIVE_VISION_OPENCL_KERNEL_DIR);
#endif
}

namespace cognitive::vision {
    class cl_image {
    public:
        using tensor_type = tensor<float, device::kind::opencl>;
        using context_type = std::shared_ptr<device::opencl::context>;

        /// Uploads `img` to the default context, or to `ctx`.
        explicit cl_image(const image& img);
        cl_image(const image& img, const context_type& ctx);

        /// A copy of a (height, width, channels) device tensor.
        static cl_image from_tensor(const tensor_type& pixels);
        /// Uninitialised pixels, for results.
        static cl_image empty_on(const context_type& ctx, std::size_t height, std::size_t width,
                                 std::size_t channels);

        /// Copies the pixels back to the host (waits for the device).
        image download() const;
        /// Deep copy: new device memory. (A plain copy of a `cl_image` shares the pixels.)
        cl_image clone() const;

        std::size_t height() const noexcept { return pixels_.shape()[0]; }
        std::size_t width() const noexcept { return pixels_.shape()[1]; }
        std::size_t channels() const noexcept { return pixels_.shape()[2]; }
        std::size_t size() const noexcept { return height() * width() * channels(); }
        const context_type& context() const { return pixels_.context(); }
        /// Dense row-major HWC; copies of a `cl_image` share it.
        const tensor_type& data() const noexcept { return pixels_; }

        cl_image pad(std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
                     border_mode mode = border_mode::constant, float value = 0.0f) const;
        cl_image pad(std::size_t amount, border_mode mode = border_mode::constant, float value = 0.0f) const;

        // ---- the operations, as members: the same names and parameters as on `vision::image` ----------
        // A member is the free function of opencl/image_processing.hpp with `*this` as first argument;
        // `name_inplace` writes the result into this image's device memory and returns it.

        // ---- colour and intensity (color::) --------------------------------
        cl_image to_grayscale() const;
        cl_image gray_to_rgb() const;
        cl_image rgb_to_hsv() const;
        cl_image hsv_to_rgb() const;
        cl_image invert() const;
        cl_image adjust_brightness_contrast(float contrast = 1.0f, float brightness = 0.0f) const;
        cl_image clamp_pixels(float low = 0.0f, float high = 255.0f) const;
        cl_image& rgb_to_hsv_inplace();
        cl_image& hsv_to_rgb_inplace();
        cl_image& invert_inplace();
        cl_image& adjust_brightness_contrast_inplace(float contrast = 1.0f, float brightness = 0.0f);
        cl_image& clamp_pixels_inplace(float low = 0.0f, float high = 255.0f);

        // ---- geometry (geometry::) -----------------------------------------
        cl_image resize(std::size_t height, std::size_t width, geometry::interpolation method = geometry::interpolation::bilinear) const;
        cl_image scale(double fx, double fy, geometry::interpolation method = geometry::interpolation::bilinear) const;
        cl_image scale(double factor, geometry::interpolation method = geometry::interpolation::bilinear) const;
        cl_image rotate(double degrees, bool expand = false, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        cl_image rotate90(int quarter_turns = 1) const;
        cl_image translate(double dx, double dy, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        cl_image flip_horizontal() const;
        cl_image flip_vertical() const;
        cl_image crop(std::size_t y, std::size_t x, std::size_t height, std::size_t width) const;
        cl_image warp_affine(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        cl_image warp_perspective(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        cl_image& rotate_inplace(double degrees, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
        cl_image& translate_inplace(double dx, double dy, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
        cl_image& flip_horizontal_inplace();
        cl_image& flip_vertical_inplace();

        // ---- filters (filter::) --------------------------------------------
        cl_image filter_2d(const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f) const;
        cl_image filter_separable(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f) const;
        cl_image box_blur(std::size_t ksize, border_mode border = border_mode::reflect) const;
        cl_image gaussian_blur(std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect) const;
        cl_image median_blur(std::size_t ksize) const;
        cl_image bilateral_filter(std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect) const;
        cl_image& filter_2d_inplace(const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f);
        cl_image& filter_separable_inplace(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f);
        cl_image& box_blur_inplace(std::size_t ksize, border_mode border = border_mode::reflect);
        cl_image& gaussian_blur_inplace(std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect);
        cl_image& median_blur_inplace(std::size_t ksize);
        cl_image& bilateral_filter_inplace(std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect);

        // ---- edges and derivatives (edge::) --------------------------------
        cl_image sobel_x(border_mode border = border_mode::reflect) const;
        cl_image sobel_y(border_mode border = border_mode::reflect) const;
        cl_image scharr_x(border_mode border = border_mode::reflect) const;
        cl_image scharr_y(border_mode border = border_mode::reflect) const;
        cl_image sobel(border_mode border = border_mode::reflect) const;
        cl_image scharr(border_mode border = border_mode::reflect) const;
        cl_image laplacian(border_mode border = border_mode::reflect) const;
        cl_image laplacian(edge::laplacian_kernel kind, border_mode border = border_mode::reflect) const;
        cl_image laplacian_of_gaussian(std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect) const;
        cl_image& sobel_x_inplace(border_mode border = border_mode::reflect);
        cl_image& sobel_y_inplace(border_mode border = border_mode::reflect);
        cl_image& scharr_x_inplace(border_mode border = border_mode::reflect);
        cl_image& scharr_y_inplace(border_mode border = border_mode::reflect);
        cl_image& sobel_inplace(border_mode border = border_mode::reflect);
        cl_image& scharr_inplace(border_mode border = border_mode::reflect);
        cl_image& laplacian_inplace(border_mode border = border_mode::reflect);
        cl_image& laplacian_inplace(edge::laplacian_kernel kind, border_mode border = border_mode::reflect);
        cl_image& laplacian_of_gaussian_inplace(std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect);

        cl_image canny(double low_threshold, double high_threshold, bool l2_gradient = false) const;

        // ---- feature detection (feature::) ---------------------------------
        cl_image harris_response(std::size_t block_size = 3, double k = 0.04, border_mode border = border_mode::reflect) const;
        cl_image shi_tomasi_response(std::size_t block_size = 3, border_mode border = border_mode::reflect) const;
        std::vector<feature::corner> harris_corners(const feature::corner_params& params = {}) const;
        std::vector<feature::corner> shi_tomasi_corners(const feature::corner_params& params = {}) const;
        std::vector<feature::hough_line> hough_lines(const feature::hough_line_params& params = {}) const;
        std::vector<feature::line_segment> hough_segments(const feature::hough_segment_params& params = {}) const;
        std::vector<feature::circle> hough_circles(std::size_t min_radius, std::size_t max_radius, const feature::hough_circle_params& params = {}) const;

        // ---- segmentation (segmentation::) ---------------------------------
        cl_image threshold(double thresh, double max_value = 255.0, segmentation::threshold_type type = segmentation::threshold_type::binary) const;
        double otsu_threshold() const;
        cl_image in_range(const std::vector<float>& lower, const std::vector<float>& upper) const;
        cl_image segment_hsv(const segmentation::hsv_range& range) const;
        cl_image apply_mask(const cl_image& mask) const;
        cl_image& threshold_inplace(double thresh, double max_value = 255.0, segmentation::threshold_type type = segmentation::threshold_type::binary);
        cl_image& apply_mask_inplace(const cl_image& mask);

        // ---- morphology (morphology::) -------------------------------------
        cl_image erode(std::size_t ksize = 3, std::size_t iterations = 1) const;
        cl_image dilate(std::size_t ksize = 3, std::size_t iterations = 1) const;
        cl_image morphology_open(std::size_t ksize = 3, std::size_t iterations = 1) const;
        cl_image morphology_close(std::size_t ksize = 3, std::size_t iterations = 1) const;
        cl_image& erode_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        cl_image& dilate_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        cl_image& morphology_open_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        cl_image& morphology_close_inplace(std::size_t ksize = 3, std::size_t iterations = 1);


    private:
        friend class cl_image_batch;   // views the whole batch as one tall picture
        explicit cl_image(tensor_type dense) : pixels_(std::move(dense)) {}
        tensor_type pixels_;
    };
}
#endif
