#pragma once

/**
 * @file opencl/batch.hpp
 * @brief Many pictures of one size in device memory (`vision::cl_image_batch`), and video frames to and
 *        from the device as 8-bit samples (`vision::cl_frame_uploader`, `upload_frame`, `download_frame`).
 *
 *     vision::cl_image_batch batch(pictures);                         // one transfer
 *     auto gray = batch.to_grayscale();                               // one kernel run for all pictures
 *     auto soft = gray.map([](const vision::cl_image& p) { return p.gaussian_blur(5, 1.2); });
 *     std::vector<vision::image> out = soft.download();               // one transfer
 *
 *     vision::cl_frame_uploader uploader;
 *     while (auto frame = video.read()) {
 *         vision::cl_image gpu = uploader.upload(*frame);             // bytes go up, floats are made there
 *         ...
 *     }
 *
 * Needs -DCOGNITIVE_USE_OPENCL=ON; without it this header is empty.
 */

#include <cognitive/config.hpp>
#include <cognitive_vision/module.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive_vision/opencl/image.hpp>
#include <cognitive_vision/opencl/image_processing.hpp>
#include <cognitive_vision/video/video_frame.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace cognitive::vision {
    /**
     * @brief `count()` pictures of one (height, width, channels), stored one after the other.
     *
     * The per-sample operations that are members run once over the whole batch. Anything that looks at
     * neighbours or moves pixels goes through `map`, which runs it picture by picture (so borders are
     * those of each picture) without waiting for the device in between.
     */
    class cl_image_batch {
    public:
        using tensor_type = tensor<float, device::kind::opencl>;
        using context_type = cl_image::context_type;

        /// Uploads the pictures in one transfer. At least one; all of the same size and channel count.
        explicit cl_image_batch(std::span<const image> pictures);
        cl_image_batch(std::span<const image> pictures, const context_type& ctx);
        /// The same for video frames, sent as bytes and converted on the device.
        explicit cl_image_batch(std::span<const video::video_frame> frames);
        cl_image_batch(std::span<const video::video_frame> frames, const context_type& ctx);

        std::size_t count() const noexcept { return pixels_.shape()[0]; }
        std::size_t height() const noexcept { return pixels_.shape()[1]; }
        std::size_t width() const noexcept { return pixels_.shape()[2]; }
        std::size_t channels() const noexcept { return pixels_.shape()[3]; }
        const context_type& context() const { return pixels_.context(); }
        /// (count, height, width, channels).
        const tensor_type& data() const noexcept { return pixels_; }

        /// A copy of picture `index`.
        cl_image at(std::size_t index) const;
        /// Replaces picture `index` (same size and channel count).
        void set(std::size_t index, const cl_image& picture);
        /// All pictures, in one transfer.
        std::vector<image> download() const;

        /// `f(picture)` for every picture; the results (all of one shape) form the new batch.
        template<class F>
        cl_image_batch map(F&& f) const {
            const cl_image first = f(at(0));
            cl_image_batch out(context(), count(), first.height(), first.width(), first.channels());
            out.set(0, first);
            for (std::size_t i = 1; i < count(); ++i) out.set(i, f(at(i)));
            return out;
        }

        // ---- per sample / per pixel: one kernel run for the whole batch ----------------------------
        cl_image_batch to_grayscale() const;
        cl_image_batch gray_to_rgb() const;
        cl_image_batch rgb_to_hsv() const;
        cl_image_batch hsv_to_rgb() const;
        cl_image_batch invert() const;
        cl_image_batch adjust_brightness_contrast(float contrast = 1.0f, float brightness = 0.0f) const;
        cl_image_batch clamp_pixels(float low = 0.0f, float high = 255.0f) const;
        cl_image_batch threshold(double thresh, double max_value = 255.0,
                                 segmentation::threshold_type type = segmentation::threshold_type::binary) const;
        cl_image_batch in_range(const std::vector<float>& lower, const std::vector<float>& upper) const;
        cl_image_batch segment_hsv(const segmentation::hsv_range& range) const;

    private:
        explicit cl_image_batch(tensor_type pixels) : pixels_(std::move(pixels)) {}
        cl_image_batch(const context_type& ctx, std::size_t count, std::size_t height, std::size_t width,
                       std::size_t channels);
        /// The batch seen as one picture of height count() * height(): the same memory.
        cl_image tall() const;
        cl_image_batch from_tall(const cl_image& result) const;

        tensor_type pixels_;
    };

    /// Uploads video frames as bytes, reusing its staging memory from frame to frame. Not thread safe.
    class cl_frame_uploader {
    public:
        cl_frame_uploader();
        explicit cl_frame_uploader(const cl_image::context_type& ctx);
        ~cl_frame_uploader();
        cl_frame_uploader(cl_frame_uploader&&) noexcept;
        cl_frame_uploader& operator=(cl_frame_uploader&&) noexcept;

        /// A new device picture holding the samples of `frame` (0 to 255).
        cl_image upload(const video::video_frame& frame);
        /// Into the memory of `into`, which must have the size and channel count of the frame.
        void upload(const video::video_frame& frame, cl_image& into);

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };

    /// One frame, once. For a stream use `cl_frame_uploader`.
    cl_image upload_frame(const video::video_frame& frame);
    cl_image upload_frame(const video::video_frame& frame, const cl_image::context_type& ctx);

    /// As `video_frame::from_image` (rounded, clamped, 1 / 3 / 4 channels), converting on the device.
    video::video_frame download_frame(const cl_image& picture, std::int64_t index = 0,
                                      double timestamp_seconds = 0.0, bool key_frame = false);
}

#endif // COGNITIVE_HAS_OPENCL
