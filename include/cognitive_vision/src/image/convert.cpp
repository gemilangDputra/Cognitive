#include <algorithm>
#include <cmath>
#include <span>
#include <type_traits>
#include <utility>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/inplace.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image/convert.hpp>

namespace cognitive::vision {
    namespace {
        constexpr const char* layout_name(image_layout l) { return l == image_layout::hwc ? "hwc" : "chw"; }

        void check_options(const tensor_options& o, std::size_t channels, const char* where) {
            if (!(o.scale != 0.0) || !std::isfinite(o.scale)) log::raise<log::code::sigma_invalid>(where, "scale", o.scale);
            if (!o.mean.empty() && o.mean.size() != channels) {
                log::raise<log::code::tensor_options_size>(where, "mean", o.mean.size(), channels);
            }
            if (!o.std.empty() && o.std.size() != channels) {
                log::raise<log::code::tensor_options_size>(where, "std", o.std.size(), channels);
            }
            for (float s : o.std) {
                if (!(s > 0.0f)) log::raise<log::code::sigma_invalid>(where, "every std value", s);
            }
        }

        bool is_plain(const tensor_options& o) { return o.scale == 1.0 && o.mean.empty() && o.std.empty(); }

        tensor<float> per_channel(const std::vector<float>& values) {
            return tensor<float>::from_flat({values.size()}, std::span<const float>(values));
        }

        /// (pixel * scale - mean) / std as a dense HWC float tensor. `fresh` tells whether it is new memory
        /// (true) or the pixels of the image itself (false: nothing was applied).
        std::pair<tensor<float>, bool> normalized(const image& img, const tensor_options& o) {
            if (is_plain(o)) return {img.data(), false};
            const bool scaled = o.scale != 1.0;
            tensor<float> a = scaled ? img.data() * static_cast<float>(o.scale) : img.data();
            tensor<float> b = o.mean.empty() ? a : a - per_channel(o.mean);
            tensor<float> c = o.std.empty() ? b : b / per_channel(o.std);
            return {std::move(c), true};
        }

        /// Undoes `normalized`: (value * std + mean) / scale, on a dense HWC float tensor.
        tensor<float> denormalized(const tensor<float>& t, const tensor_options& o) {
            tensor<float> a = o.std.empty() ? t : t * per_channel(o.std);
            tensor<float> b = o.mean.empty() ? a : a + per_channel(o.mean);
            return o.scale == 1.0 ? b : b / static_cast<float>(o.scale);
        }

        template<class T>
        T cast_sample(float v) {
            if constexpr (std::is_same_v<T, std::uint8_t>) {
                return std::isnan(v) ? std::uint8_t{0} : static_cast<std::uint8_t>(std::lrint(std::clamp(v, 0.0f, 255.0f)));
            } else {
                return static_cast<T>(v);
            }
        }

        const std::ptrdiff_t to_chw[] = {2, 0, 1};
        const std::ptrdiff_t to_hwc[] = {1, 2, 0};
    }

    // ---- members of image --------------------------------------------------------------------------

    tensor<float> image::as_tensor(image_layout lay) {
        return lay == image_layout::hwc ? pixels_ : pixels_.permute(to_chw);
    }
    tensor<float> image::as_tensor(image_layout lay) const {
        return lay == image_layout::hwc ? pixels_.permute({0, 1, 2}) : pixels_.permute(to_chw);
    }

    tensor<float> image::to_tensor(const tensor_options& options) const {
        return cognitive::vision::to_tensor<float>(*this, options);
    }

    image& image::assign_tensor(const tensor<float>& values, image_layout lay) {
        tensor<float> hwc = lay == image_layout::chw && values.ndim() == 3 ? values.permute(to_hwc).copy()
                                                                            : values.copy();
        if (hwc.ndim() == 2) hwc = hwc.unsqueeze(2);
        if (hwc.ndim() != 3 || hwc.shape()[0] != height_ || hwc.shape()[1] != width_ || hwc.shape()[2] != channels_) {
            log::raise<log::code::image_inplace_shape>("image::assign_tensor()", height_, width_, channels_,
                                                       hwc.ndim() == 3 ? hwc.shape()[0] : 0,
                                                       hwc.ndim() == 3 ? hwc.shape()[1] : 0,
                                                       hwc.ndim() == 3 ? hwc.shape()[2] : 0);
        }
        const auto in = hwc.request_read();
        auto out = pixels_.request_write();
        std::copy_n(in.data(), size(), out.data());
        return *this;
    }

    // ---- free functions ------------------------------------------------------------------------------

    template<class T>
    tensor<T> to_tensor(const image& img, const tensor_options& options) {
        check_options(options, img.channels(), "to_tensor()");
        auto [hwc, fresh] = normalized(img, options);
        const bool chw = options.layout == image_layout::chw;

        if constexpr (std::is_same_v<T, float>) {
            if (chw) return hwc.permute(to_chw).copy();
            return fresh ? std::move(hwc) : hwc.copy();
        } else {
            tensor<T> out = tensor<T>::zeros({img.height(), img.width(), img.channels()});
            {
                const auto in = hwc.request_read();
                auto dst = out.request_write();
                const float* src = in.data();
                T* d = dst.data();
                for (std::size_t i = 0; i < img.size(); ++i) d[i] = cast_sample<T>(src[i]);
            }
            return chw ? out.permute(to_chw).copy() : std::move(out);
        }
    }

    template<class T>
    image from_tensor(const tensor<T>& values, const tensor_options& options) {
        const bool chw = options.layout == image_layout::chw;
        if (values.ndim() != 2 && values.ndim() != 3) {
            log::raise<log::code::image_layout_shape>("from_tensor()", layout_name(options.layout),
                                                      chw ? "(channels, height, width)" : "(height, width, channels)",
                                                      shape_text(values.shape()));
        }
        // Dense HWC float tensor of the values.
        tensor<float> hwc = [&]() -> tensor<float> {
            if constexpr (std::is_same_v<T, float>) {
                return chw && values.ndim() == 3 ? values.permute(to_hwc) : values;   // image::from_tensor copies a view
            } else {
                const tensor<T> dense = chw && values.ndim() == 3 ? values.permute(to_hwc).copy() : values.copy();
                tensor<float> out = tensor<float>::zeros(dense.shape());
                const auto in = dense.request_read();
                auto dst = out.request_write();
                for (std::size_t i = 0; i < dense.size(); ++i) dst.data()[i] = static_cast<float>(in.data()[i]);
                return out;
            }
        }();
        const std::size_t channels = hwc.ndim() == 3 ? hwc.shape()[2] : 1;
        check_options(options, channels, "from_tensor()");
        if (is_plain(options)) return image::from_tensor(std::move(hwc));
        tensor<float> flat = hwc.ndim() == 2 ? hwc.unsqueeze(2) : hwc;
        return image::from_tensor(denormalized(flat, options));
    }

    template<class T>
    tensor<T> to_batch(std::span<const image> images, const tensor_options& options) {
        if (images.empty()) log::raise<log::code::batch_empty>("to_batch()");
        const image& first = images.front();
        for (const image& img : images) {
            if (!same_size(first, img)) {
                log::raise<log::code::image_size_mismatch>("to_batch()", first.height(), first.width(), img.height(), img.width());
            }
            detail::require_channels(img, "to_batch()", first.channels());
        }
        const std::size_t n = images.size(), h = first.height(), w = first.width(), c = first.channels();
        tensor<T> out = tensor<T>::zeros(options.layout == image_layout::hwc ? shape_t{n, h, w, c} : shape_t{n, c, h, w});
        for (std::size_t i = 0; i < n; ++i) out.select(0, static_cast<std::ptrdiff_t>(i)) += to_tensor<T>(images[i], options);
        return out;
    }

    template<class T>
    std::vector<image> from_batch(const tensor<T>& batch, const tensor_options& options) {
        if (batch.ndim() != 4) {
            log::raise<log::code::image_layout_shape>("from_batch()", layout_name(options.layout),
                                                      options.layout == image_layout::chw ? "(n, channels, height, width)"
                                                                                           : "(n, height, width, channels)",
                                                      shape_text(batch.shape()));
        }
        std::vector<image> out;
        out.reserve(batch.shape()[0]);
        for (std::size_t i = 0; i < batch.shape()[0]; ++i) {
            out.push_back(from_tensor<T>(batch.select(0, static_cast<std::ptrdiff_t>(i)), options));
        }
        return out;
    }

    template tensor<float> to_tensor<float>(const image&, const tensor_options&);
    template tensor<double> to_tensor<double>(const image&, const tensor_options&);
    template tensor<std::uint8_t> to_tensor<std::uint8_t>(const image&, const tensor_options&);
    template image from_tensor<float>(const tensor<float>&, const tensor_options&);
    template image from_tensor<double>(const tensor<double>&, const tensor_options&);
    template image from_tensor<std::uint8_t>(const tensor<std::uint8_t>&, const tensor_options&);
    template tensor<float> to_batch<float>(std::span<const image>, const tensor_options&);
    template tensor<double> to_batch<double>(std::span<const image>, const tensor_options&);
    template tensor<std::uint8_t> to_batch<std::uint8_t>(std::span<const image>, const tensor_options&);
    template std::vector<image> from_batch<float>(const tensor<float>&, const tensor_options&);
    template std::vector<image> from_batch<double>(const tensor<double>&, const tensor_options&);
    template std::vector<image> from_batch<std::uint8_t>(const tensor<std::uint8_t>&, const tensor_options&);
}
