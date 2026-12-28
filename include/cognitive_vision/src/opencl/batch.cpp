// cl_image_batch and the video frame transfers.

#include <algorithm>
#include <vector>

#include <cognitive/geometry/text.hpp>
#include "opencl/kernels.hpp"
#include <cognitive_vision/opencl/batch.hpp>
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision {
    namespace {
        using floats = device::opencl::buffer<float>;
        using bytes = device::opencl::buffer<cl_uchar>;
        using context_type = cl_image::context_type;

        floats& writable(const cl_image_batch::tensor_type& pixels) { return const_cast<floats&>(pixels.cl_buffer()); }

        /// Queues a copy of `count` floats between two buffers of one context.
        void copy(const context_type& ctx, const floats& from, std::size_t from_at, floats& to, std::size_t to_at,
                  std::size_t count) {
            to.mark_modified();
            device::opencl::check(clEnqueueCopyBuffer(ctx->queue(), from.handle(), to.handle(),
                                                      from_at * sizeof(float), to_at * sizeof(float),
                                                      count * sizeof(float), 0, nullptr, nullptr),
                                  "clEnqueueCopyBuffer");
            device::opencl::check(clFlush(ctx->queue()), "clFlush");
        }

        /// Blocking write of the frame bytes into `staging`, then the conversion into out[first...].
        void convert_frame(const context_type& ctx, const video::video_frame& frame, bytes& staging, floats& out,
                           std::size_t first) {
            const std::size_t count = frame.data().size();
            device::opencl::check(clEnqueueWriteBuffer(ctx->queue(), staging.handle(), CL_TRUE, 0, count,
                                                       frame.data().data(), 0, nullptr, nullptr),
                                  "clEnqueueWriteBuffer");
            out.mark_modified();
            detail::kernel(ctx, "bytes_to_float").run(count, staging, out, static_cast<cl_ulong>(first));
        }

        template<class T>
        void require_same_shape(const T& a, std::size_t height, std::size_t width, std::size_t channels) {
            if (a.height() != height || a.width() != width) {
                log::raise<log::code::image_size_mismatch>("cl_image_batch()", height, width, a.height(), a.width());
            }
            if (a.channels() != channels) {
                log::raise<log::code::image_channels>("cl_image_batch()", a.channels(), "cl_image_batch()", channels);
            }
        }

        cl_image_batch::tensor_type upload_pictures(std::span<const image> pictures, const context_type& ctx) {
            if (pictures.empty()) log::raise<log::code::image_empty>("cl_image_batch()");
            const std::size_t h = pictures[0].height(), w = pictures[0].width(), c = pictures[0].channels();
            std::vector<float> host;
            host.reserve(pictures.size() * pictures[0].size());
            for (const image& p : pictures) {
                require_same_shape(p, h, w, c);
                const auto access = p.data().request_read();
                const float* first = access.data() + p.data().offset();
                host.insert(host.end(), first, first + p.size());
            }
            return cl_image_batch::tensor_type::from_flat_on(ctx, {pictures.size(), h, w, c}, host);
        }

        cl_image_batch::tensor_type upload_frames(std::span<const video::video_frame> frames, const context_type& ctx) {
            if (frames.empty()) log::raise<log::code::image_empty>("cl_image_batch()");
            const std::size_t h = frames[0].height(), w = frames[0].width(), c = frames[0].channels();
            auto pixels = cl_image_batch::tensor_type::empty_on(ctx, {frames.size(), h, w, c});
            bytes staging(ctx, h * w * c);
            for (std::size_t i = 0; i < frames.size(); ++i) {
                require_same_shape(frames[i], h, w, c);
                convert_frame(ctx, frames[i], staging, writable(pixels), i * h * w * c);
            }
            return pixels;
        }
    }

    // ---- batch --------------------------------------------------------------------------------
    cl_image_batch::cl_image_batch(std::span<const image> pictures)
        : cl_image_batch(pictures, device::opencl::default_context()) {}
    cl_image_batch::cl_image_batch(std::span<const image> pictures, const context_type& ctx)
        : pixels_(upload_pictures(pictures, ctx)) {}
    cl_image_batch::cl_image_batch(std::span<const video::video_frame> frames)
        : cl_image_batch(frames, device::opencl::default_context()) {}
    cl_image_batch::cl_image_batch(std::span<const video::video_frame> frames, const context_type& ctx)
        : pixels_(upload_frames(frames, ctx)) {}
    cl_image_batch::cl_image_batch(const context_type& ctx, std::size_t count, std::size_t height,
                                   std::size_t width, std::size_t channels)
        : pixels_(tensor_type::empty_on(ctx, {count, height, width, channels})) {}

    cl_image cl_image_batch::at(std::size_t index) const {
        if (index >= count()) {
            const auto n = static_cast<std::ptrdiff_t>(count());
            log::raise<log::code::index_out_of_range>("cl_image_batch()", static_cast<std::ptrdiff_t>(index), 0, count(), n, n - 1);
        }
        cl_image out = cl_image::empty_on(context(), height(), width(), channels());
        copy(context(), pixels_.cl_buffer(), index * out.size(), const_cast<floats&>(detail::pixels(out)), 0,
             out.size());
        return out;
    }

    void cl_image_batch::set(std::size_t index, const cl_image& picture) {
        if (index >= count()) {
            const auto n = static_cast<std::ptrdiff_t>(count());
            log::raise<log::code::index_out_of_range>("cl_image_batch()", static_cast<std::ptrdiff_t>(index), 0, count(), n, n - 1);
        }
        require_same_shape(picture, height(), width(), channels());
        if (picture.context() != context()) log::raise<log::code::device_mismatch>("cl_image_batch::set()");
        copy(context(), detail::pixels(picture), 0, writable(pixels_), index * picture.size(), picture.size());
    }

    std::vector<image> cl_image_batch::download() const {
        const std::vector<float> host = pixels_.cl_buffer().read();
        const std::size_t each = height() * width() * channels();
        std::vector<image> out;
        out.reserve(count());
        for (std::size_t i = 0; i < count(); ++i) {
            out.push_back(image::from_tensor(tensor<float>::from_flat(
                {height(), width(), channels()}, std::span<const float>(host.data() + i * each, each))));
        }
        return out;
    }

    cl_image cl_image_batch::tall() const {
        const auto rows = static_cast<std::ptrdiff_t>(count() * height());
        return cl_image(pixels_.reshape({rows, static_cast<std::ptrdiff_t>(width()),
                                         static_cast<std::ptrdiff_t>(channels())}));
    }

    cl_image_batch cl_image_batch::from_tall(const cl_image& result) const {
        return cl_image_batch(result.data().reshape(
            {static_cast<std::ptrdiff_t>(count()), static_cast<std::ptrdiff_t>(height()),
             static_cast<std::ptrdiff_t>(width()), static_cast<std::ptrdiff_t>(result.channels())}));
    }

    cl_image_batch cl_image_batch::to_grayscale() const { return from_tall(tall().to_grayscale()); }
    cl_image_batch cl_image_batch::gray_to_rgb() const { return from_tall(tall().gray_to_rgb()); }
    cl_image_batch cl_image_batch::rgb_to_hsv() const { return from_tall(tall().rgb_to_hsv()); }
    cl_image_batch cl_image_batch::hsv_to_rgb() const { return from_tall(tall().hsv_to_rgb()); }
    cl_image_batch cl_image_batch::invert() const { return from_tall(tall().invert()); }
    cl_image_batch cl_image_batch::adjust_brightness_contrast(float contrast, float brightness) const {
        return from_tall(tall().adjust_brightness_contrast(contrast, brightness));
    }
    cl_image_batch cl_image_batch::clamp_pixels(float low, float high) const {
        return from_tall(tall().clamp_pixels(low, high));
    }
    cl_image_batch cl_image_batch::threshold(double thresh, double max_value,
                                             segmentation::threshold_type type) const {
        return from_tall(tall().threshold(thresh, max_value, type));
    }
    cl_image_batch cl_image_batch::in_range(const std::vector<float>& lower, const std::vector<float>& upper) const {
        return from_tall(tall().in_range(lower, upper));
    }
    cl_image_batch cl_image_batch::segment_hsv(const segmentation::hsv_range& range) const {
        return from_tall(tall().segment_hsv(range));
    }

    // ---- video frames -------------------------------------------------------------------------
    struct cl_frame_uploader::impl {
        context_type ctx;
        std::unique_ptr<bytes> staging;

        bytes& room(std::size_t count) {
            if (!staging || staging->size() != count) staging = std::make_unique<bytes>(ctx, count);
            return *staging;
        }
    };

    cl_frame_uploader::cl_frame_uploader() : cl_frame_uploader(device::opencl::default_context()) {}
    cl_frame_uploader::cl_frame_uploader(const context_type& ctx) : impl_(std::make_unique<impl>()) { impl_->ctx = ctx; }
    cl_frame_uploader::~cl_frame_uploader() = default;
    cl_frame_uploader::cl_frame_uploader(cl_frame_uploader&&) noexcept = default;
    cl_frame_uploader& cl_frame_uploader::operator=(cl_frame_uploader&&) noexcept = default;

    cl_image cl_frame_uploader::upload(const video::video_frame& frame) {
        cl_image out = cl_image::empty_on(impl_->ctx, frame.height(), frame.width(), frame.channels());
        upload(frame, out);
        return out;
    }

    void cl_frame_uploader::upload(const video::video_frame& frame, cl_image& into) {
        if (into.height() != frame.height() || into.width() != frame.width() || into.channels() != frame.channels()) {
            log::raise<log::code::image_inplace_shape>("cl_frame_uploader::upload()", into.height(), into.width(),
                                                       into.channels(), frame.height(), frame.width(),
                                                       frame.channels());
        }
        if (into.context() != impl_->ctx) log::raise<log::code::device_mismatch>("cl_frame_uploader::upload()");
        convert_frame(impl_->ctx, frame, impl_->room(into.size()),
                      const_cast<floats&>(detail::pixels(into)), 0);
    }

    cl_image upload_frame(const video::video_frame& frame) {
        return upload_frame(frame, device::opencl::default_context());
    }
    cl_image upload_frame(const video::video_frame& frame, const context_type& ctx) {
        return cl_frame_uploader(ctx).upload(frame);
    }

    video::video_frame download_frame(const cl_image& picture, std::int64_t index, double timestamp_seconds,
                                      bool key_frame) {
        video::pixel_format format;
        switch (picture.channels()) {
            case 1:  format = video::pixel_format::gray8; break;
            case 3:  format = video::pixel_format::rgb24; break;
            case 4:  format = video::pixel_format::rgba32; break;
            default:
                log::raise<log::code::image_channels>("video_frame::from_image()", picture.channels(), "video_frame",
                                                      "1, 3 or 4");
        }
        bytes out(picture.context(), picture.size());
        detail::kernel(picture, "float_to_bytes").run(picture.size(), detail::pixels(picture), out);
        return video::video_frame(picture.width(), picture.height(), format, out.read(), index, timestamp_seconds,
                                  key_frame);
    }
}
#endif
