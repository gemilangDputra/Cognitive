#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/image/layout.hpp>
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>
#include <cognitive_vision/image_processing/segmentation/hsv_range.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold_type.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image/image.hpp
 * @brief `vision::image`: a picture stored as a `tensor<float>` of shape (height, width, channels).
 *
 * All image mathematics in cognitive_vision is tensor mathematics: an image *is*
 * a tensor with a few guarantees, so every `tensor` operation can be used on
 * `img.data()` directly (arithmetic, `sum`, `max`, `matmul`, views, ...). This header brings the
 * tensor itself (`<cognitive/tensor/core.hpp>`, which includes `+ - * /`); include the
 * `<cognitive/ops/...>` header of any other operation you use on the pixels.
 *
 *  - Layout: (height, width, channels), row-major, densely packed (HWC). `as_tensor` / `to_tensor`
 *    and `from_tensor` / `assign_tensor` move pixels to and from tensors in HWC or CHW.
 *  - Values: `float`, nominally 0 to 255 (0 = black, 255 = full intensity), the
 *    same scale as 8-bit pictures. Filters may leave that range (a Sobel derivative is
 *    negative on one side of an edge); `to_u8()` clamps and rounds.
 *  - Channels: 1 (gray or a mask), 3 (RGB) or 4 (RGBA). Other counts are allowed
 *    for generic data (an HSV image has 3, see image_processing/color/color_space.hpp).
 *  - An image is never empty: height, width and channels are at least 1.
 *
 * Like `tensor`, an `image` is a handle: copying it shares the pixels, `clone()`
 * is the deep copy.
 *
 * Three ways to call an operation, the same result:
 *
 *     image b = filter::gaussian_blur(img, 5, 1.2);   // free function: the operation itself
 *     image b = img.gaussian_blur(5, 1.2);             // member: forwards to the free function
 *     img.gaussian_blur_inplace(5, 1.2);               // in place: the pixels of `img` become the result
 *
 * The members need only this header (the operations are in the library); the free functions are
 * declared in image_processing/<family>/*.hpp. In-place forms exist where the result has the size of
 * the input; an operation that changes the size or the channel count (resize, crop, to_grayscale,
 * canny, ...) is written `img = img.resize(...)`.
 */

namespace cognitive::vision {
    class image {
    public:
        using value_type = float;

        /// A black image (all zeros). Height, width and channels must be at least 1.
        image(std::size_t height, std::size_t width, std::size_t channels = 3);

        /// An image with every sample set to `value`.
        static image full(std::size_t height, std::size_t width, std::size_t channels, float value);

        /// Wraps a tensor of shape (height, width) or (height, width, channels); with `image_layout::chw`
        /// a 3-d tensor is read as (channels, height, width). A 2-d tensor becomes a 1-channel image.
        /// The pixels are shared when the tensor is already dense, row-major and HWC, and copied otherwise.
        static image from_tensor(tensor<float> pixels, image_layout layout = image_layout::hwc);

        /// From 8-bit samples in row-major (y, x, channel) order.
        static image from_u8(std::span<const std::uint8_t> samples,
                             std::size_t height, std::size_t width, std::size_t channels);

        std::size_t height() const noexcept { return height_; }
        std::size_t width() const noexcept { return width_; }
        std::size_t channels() const noexcept { return channels_; }
        /// Number of samples: height * width * channels.
        std::size_t size() const noexcept { return height_ * width_ * channels_; }

        /// The pixels as a (height, width, channels) tensor, for tensor mathematics.
        tensor<float>& data() noexcept { return pixels_; }
        const tensor<float>& data() const noexcept { return pixels_; }

        /// One sample; throws when (y, x, channel) is outside the image.
        float at(std::size_t y, std::size_t x, std::size_t channel = 0) const;

        /// A view (height, width) of one channel; it shares the pixels.
        tensor<float> plane(std::size_t channel);
        tensor<float> plane(std::size_t channel) const;

        /// Deep copy: new pixels.
        image clone() const;

        /// 8-bit samples in row-major (y, x, channel) order, rounded and clamped to [0, 255].
        std::vector<std::uint8_t> to_u8() const;

        // ---- tensors ---------------------------------------------------------------------------------

        /// The pixels as a tensor *view* (nothing is copied, writes reach the image): (h, w, c) for
        /// `hwc`, (c, h, w) for `chw` (a permuted view: not dense, `.copy()` makes it dense). The const
        /// overloads give a read-only view.
        tensor<float> as_tensor(image_layout layout = image_layout::hwc);
        tensor<float> as_tensor(image_layout layout = image_layout::hwc) const;

        /// A new dense tensor with the pixels in the layout, scale and normalisation of `options`
        /// (see image/layout.hpp). For other element types and batches see image/convert.hpp.
        tensor<float> to_tensor(const tensor_options& options = {}) const;

        /// In-place counterpart of `from_tensor`: writes the tensor into the pixels of this image. The tensor
        /// must have the size of the image (E0930); a 3-d tensor is read in `layout`.
        image& assign_tensor(const tensor<float>& pixels, image_layout layout = image_layout::hwc);

        // ---- borders -----------------------------------------------------------------------------------

        /// A larger image with extra rows / columns filled by `mode` (see image/border.hpp).
        image pad(std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
                  border_mode mode = border_mode::constant, float value = 0.0f) const;
        image pad(std::size_t amount, border_mode mode = border_mode::constant, float value = 0.0f) const;

        // ---- the operations of image_processing/<family>/: members forward to the free functions -------
        // A member is the free function with `*this` as first argument; `name_inplace` writes the result
        // into this image and returns it. Read the header of the family for what each one does.

        // ---- colour and intensity (color::) --------------------------------
        image to_grayscale() const;
        image gray_to_rgb() const;
        image rgb_to_hsv() const;
        image hsv_to_rgb() const;
        image invert() const;
        image adjust_brightness_contrast(float contrast = 1.0f, float brightness = 0.0f) const;
        image clamp_pixels(float low = 0.0f, float high = 255.0f) const;
        image& rgb_to_hsv_inplace();
        image& hsv_to_rgb_inplace();
        image& invert_inplace();
        image& adjust_brightness_contrast_inplace(float contrast = 1.0f, float brightness = 0.0f);
        image& clamp_pixels_inplace(float low = 0.0f, float high = 255.0f);

        // ---- geometry (geometry::) -----------------------------------------
        image resize(std::size_t height, std::size_t width, geometry::interpolation method = geometry::interpolation::bilinear) const;
        image scale(double fx, double fy, geometry::interpolation method = geometry::interpolation::bilinear) const;
        image scale(double factor, geometry::interpolation method = geometry::interpolation::bilinear) const;
        image rotate(double degrees, bool expand = false, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        image rotate90(int quarter_turns = 1) const;
        image translate(double dx, double dy, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        image flip_horizontal() const;
        image flip_vertical() const;
        image crop(std::size_t y, std::size_t x, std::size_t height, std::size_t width) const;
        image warp_affine(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        image warp_perspective(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f) const;
        image& rotate_inplace(double degrees, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
        image& translate_inplace(double dx, double dy, geometry::interpolation method = geometry::interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
        image& flip_horizontal_inplace();
        image& flip_vertical_inplace();

        // ---- filters (filter::) --------------------------------------------
        image filter_2d(const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f) const;
        image filter_separable(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f) const;
        image box_blur(std::size_t ksize, border_mode border = border_mode::reflect) const;
        image gaussian_blur(std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect) const;
        image median_blur(std::size_t ksize) const;
        image bilateral_filter(std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect) const;
        image& filter_2d_inplace(const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f);
        image& filter_separable_inplace(const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f);
        image& box_blur_inplace(std::size_t ksize, border_mode border = border_mode::reflect);
        image& gaussian_blur_inplace(std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect);
        image& median_blur_inplace(std::size_t ksize);
        image& bilateral_filter_inplace(std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect);

        // ---- edges and derivatives (edge::) --------------------------------
        image sobel_x(border_mode border = border_mode::reflect) const;
        image sobel_y(border_mode border = border_mode::reflect) const;
        image scharr_x(border_mode border = border_mode::reflect) const;
        image scharr_y(border_mode border = border_mode::reflect) const;
        image sobel(border_mode border = border_mode::reflect) const;
        image scharr(border_mode border = border_mode::reflect) const;
        image laplacian(border_mode border = border_mode::reflect) const;
        image laplacian(edge::laplacian_kernel kind, border_mode border = border_mode::reflect) const;
        image laplacian_of_gaussian(std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect) const;
        image canny(double low_threshold, double high_threshold, bool l2_gradient = false) const;
        image& sobel_x_inplace(border_mode border = border_mode::reflect);
        image& sobel_y_inplace(border_mode border = border_mode::reflect);
        image& scharr_x_inplace(border_mode border = border_mode::reflect);
        image& scharr_y_inplace(border_mode border = border_mode::reflect);
        image& sobel_inplace(border_mode border = border_mode::reflect);
        image& scharr_inplace(border_mode border = border_mode::reflect);
        image& laplacian_inplace(border_mode border = border_mode::reflect);
        image& laplacian_inplace(edge::laplacian_kernel kind, border_mode border = border_mode::reflect);
        image& laplacian_of_gaussian_inplace(std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect);

        // ---- feature detection (feature::) ---------------------------------
        image harris_response(std::size_t block_size = 3, double k = 0.04, border_mode border = border_mode::reflect) const;
        image shi_tomasi_response(std::size_t block_size = 3, border_mode border = border_mode::reflect) const;
        std::vector<feature::corner> harris_corners(const feature::corner_params& params = {}) const;
        std::vector<feature::corner> shi_tomasi_corners(const feature::corner_params& params = {}) const;
        std::vector<feature::hough_line> hough_lines(const feature::hough_line_params& params = {}) const;
        std::vector<feature::line_segment> hough_segments(const feature::hough_segment_params& params = {}) const;
        std::vector<feature::circle> hough_circles(std::size_t min_radius, std::size_t max_radius, const feature::hough_circle_params& params = {}) const;

        // ---- segmentation (segmentation::) ---------------------------------
        image threshold(double thresh, double max_value = 255.0, segmentation::threshold_type type = segmentation::threshold_type::binary) const;
        double otsu_threshold() const;
        image in_range(const std::vector<float>& lower, const std::vector<float>& upper) const;
        image segment_hsv(const segmentation::hsv_range& range) const;
        image apply_mask(const image& mask) const;
        image& threshold_inplace(double thresh, double max_value = 255.0, segmentation::threshold_type type = segmentation::threshold_type::binary);
        image& apply_mask_inplace(const image& mask);

        // ---- morphology (morphology::) -------------------------------------
        image erode(std::size_t ksize = 3, std::size_t iterations = 1) const;
        image dilate(std::size_t ksize = 3, std::size_t iterations = 1) const;
        image morphology_open(std::size_t ksize = 3, std::size_t iterations = 1) const;
        image morphology_close(std::size_t ksize = 3, std::size_t iterations = 1) const;
        image& erode_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        image& dilate_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        image& morphology_open_inplace(std::size_t ksize = 3, std::size_t iterations = 1);
        image& morphology_close_inplace(std::size_t ksize = 3, std::size_t iterations = 1);

    private:
        explicit image(tensor<float> dense);   // dense: row-major, offset 0, rank 3, no checks

        tensor<float> pixels_;
        std::size_t height_ = 0;
        std::size_t width_ = 0;
        std::size_t channels_ = 0;
    };

    /// Same height and width (the channel count may differ).
    bool same_size(const image& a, const image& b) noexcept;
}
