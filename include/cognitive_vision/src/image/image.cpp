#include <algorithm>
#include <cmath>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive_vision/image/image.hpp>

namespace cognitive::vision {
    namespace {
        tensor<float> make_zeros(std::size_t h, std::size_t w, std::size_t c) {
            if (h == 0 || w == 0 || c == 0) log::raise<log::code::image_empty>("image()");
            return tensor<float>::zeros({h, w, c});
        }
    }

    image::image(tensor<float> dense)
        : pixels_(std::move(dense)),
          height_(pixels_.shape()[0]),
          width_(pixels_.shape()[1]),
          channels_(pixels_.shape()[2]) {}

    image::image(std::size_t height, std::size_t width, std::size_t channels)
        : image(make_zeros(height, width, channels)) {}

    image image::full(std::size_t height, std::size_t width, std::size_t channels, float value) {
        image out(height, width, channels);
        out.pixels_.fill(value);
        return out;
    }

    image image::from_tensor(tensor<float> pixels, image_layout lay) {
        if (pixels.ndim() != 2 && pixels.ndim() != 3) {
            if (lay == image_layout::chw) {
                log::raise<log::code::image_layout_shape>("image::from_tensor()", "chw", "(channels, height, width)",
                                                          shape_text(pixels.shape()));
            }
            log::raise<log::code::image_tensor_shape>("image::from_tensor()", shape_text(pixels.shape()));
        }
        // (c, h, w) -> (h, w, c): a view; it is not dense, so the code below copies it.
        if (lay == image_layout::chw && pixels.ndim() == 3) pixels = pixels.permute({1, 2, 0});
        for (std::size_t extent : pixels.shape()) {
            if (extent == 0) log::raise<log::code::image_empty>("image::from_tensor()");
        }
        if (pixels.ndim() == 2) pixels = pixels.unsqueeze(2);

        const bool dense = pixels.layout() == layout::row_major && properties::is_contiguous(pixels) &&
                           pixels.offset() == 0 && !pixels.is_read_only();
        if (!dense) {
            tensor<float> fresh = tensor<float>::zeros(pixels.shape());
            fresh += pixels;   // broadcasting add into row-major storage: works for any source layout
            pixels = std::move(fresh);
        }
        return image(std::move(pixels));
    }

    image image::from_u8(std::span<const std::uint8_t> samples, std::size_t height, std::size_t width,
                         std::size_t channels) {
        image out(height, width, channels);
        if (samples.size() != out.size()) {
            log::raise<log::code::value_count>("image::from_u8()", shape_text(out.pixels_.shape()), out.size(),
                                               samples.size());
        }
        auto access = out.pixels_.request_write();
        float* dst = access.data();
        for (std::size_t i = 0; i < samples.size(); ++i) dst[i] = static_cast<float>(samples[i]);
        return out;
    }

    float image::at(std::size_t y, std::size_t x, std::size_t channel) const {
        return pixels_.at({y, x, channel});
    }

    tensor<float> image::plane(std::size_t channel) { return pixels_.select(2, static_cast<std::ptrdiff_t>(channel)); }
    tensor<float> image::plane(std::size_t channel) const {
        return pixels_.select(2, static_cast<std::ptrdiff_t>(channel));
    }

    image image::clone() const { return image(pixels_.copy()); }

    std::vector<std::uint8_t> image::to_u8() const {
        std::vector<std::uint8_t> out(size());
        const auto access = pixels_.request_read();
        const float* src = access.data();
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float v = src[i];
            out[i] = std::isnan(v) ? std::uint8_t{0}
                                   : static_cast<std::uint8_t>(std::lrint(std::clamp(v, 0.0f, 255.0f)));
        }
        return out;
    }

    bool same_size(const image& a, const image& b) noexcept {
        return a.height() == b.height() && a.width() == b.width();
    }
}
