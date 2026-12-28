#include <algorithm>
#include <cmath>
#include <vector>

#include <cognitive/geometry/text.hpp>
#include "opencl/kernels.hpp"
#include <cognitive_vision/image_processing/filter/kernel.hpp>
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::filter {
    namespace {
        using weights = device::opencl::buffer<float>;
        /// Up to this size the median sorts a private copy of the window; above it, it bisects over the values.
        constexpr std::size_t median_sort_limit = 9;

        void require_odd(std::size_t ksize, const char* where) {
            if (ksize == 0 || ksize % 2 == 0) log::raise<log::code::kernel_size>(where, ksize);
        }

        void warn_large(const cl_image& img, std::size_t ksize, const char* where) {
            if (ksize > img.height() || ksize > img.width()) {
                log::warn<log::code::kernel_exceeds_image>(where, ksize, img.height(), img.width());
            }
        }

        std::vector<float> values_1d(const tensor<float>& k) {
            if (k.ndim() != 1) log::raise<log::code::kernel_shape>("filter_separable()", "1-d", shape_text(k.shape()));
            require_odd(k.size(), "filter_separable()");
            std::vector<float> out(k.size());
            for (std::size_t i = 0; i < out.size(); ++i) out[i] = k.at({i});
            return out;
        }
    }

    cl_image filter_2d(const cl_image& img, const tensor<float>& kernel, border_mode border, float border_value) {
        if (kernel.ndim() != 2) log::raise<log::code::kernel_shape>("filter_2d()", "2-d", shape_text(kernel.shape()));
        const std::size_t kh = kernel.shape()[0], kw = kernel.shape()[1];
        require_odd(kh, "filter_2d()");
        require_odd(kw, "filter_2d()");
        std::vector<float> host(kh * kw);
        for (std::size_t i = 0; i < kh; ++i) {
            for (std::size_t j = 0; j < kw; ++j) host[i * kw + j] = kernel.at({i, j});
        }
        cl_image out = detail::like(img);
        const weights device_kernel(img.context(), host);
        const auto apply = [&](const auto& run) {
            run(detail::pixels(img), detail::pixels(out), device_kernel, detail::i64(img.height()),
                detail::i64(img.width()), detail::i64(img.channels()), detail::i64(kh), detail::i64(kw),
                detail::mode_of(border), border_value);
        };
        bool tiled = false;
        apply([&](const auto&... args) {
            tiled = detail::run_tiled(detail::kernel(img, "filter_2d_tiled"), *img.context(), img.height(),
                                      img.width(), img.channels(), kw / 2, kh / 2, 1, args...);
        });
        if (!tiled) apply([&](const auto&... args) { detail::kernel(img, "filter_2d").run(img.size(), args...); });
        return out;
    }

    cl_image filter_separable(const cl_image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y,
                              border_mode border, float border_value) {
        const std::vector<float> x = values_1d(kernel_x), y = values_1d(kernel_y);
        float outside = 0.0f;
        for (const float w : x) outside += border_value * w;

        cl_image rows = detail::like(img), out = detail::like(img);
        detail::kernel(img, "filter_x").run(
            img.size(), detail::pixels(img), detail::pixels(rows), weights(img.context(), x), detail::i64(img.width()),
            detail::i64(img.channels()), detail::i64(x.size()), detail::mode_of(border), border_value);
        detail::kernel(img, "filter_y").run(
            img.size(), detail::pixels(rows), detail::pixels(out), weights(img.context(), y), detail::i64(img.height()),
            detail::i64(img.width()), detail::i64(img.channels()), detail::i64(y.size()), detail::mode_of(border),
            outside);
        return out;
    }

    cl_image box_blur(const cl_image& img, std::size_t ksize, border_mode border) {
        require_odd(ksize, "box_blur()");
        warn_large(img, ksize, "box_blur()");
        const tensor<float> k = tensor<float>::full({ksize}, 1.0f / static_cast<float>(ksize));
        return filter_separable(img, k, k, border);
    }

    cl_image gaussian_blur(const cl_image& img, std::size_t ksize, double sigma, border_mode border) {
        if (ksize == 0) {
            if (!(sigma > 0.0)) log::raise<log::code::sigma_invalid>("gaussian_blur()", "sigma (when ksize is 0)", sigma);
            ksize = 2 * static_cast<std::size_t>(std::ceil(3.0 * sigma)) + 1;
        }
        require_odd(ksize, "gaussian_blur()");
        warn_large(img, ksize, "gaussian_blur()");
        const tensor<float> k = gaussian_kernel(ksize, sigma);
        return filter_separable(img, k, k, border);
    }

    cl_image median_blur(const cl_image& img, std::size_t ksize) {
        require_odd(ksize, "median_blur()");
        if (ksize == 1) return cl_image::from_tensor(img.data());
        warn_large(img, ksize, "median_blur()");
        cl_image out = detail::like(img);
        const std::size_t h = img.height(), w = img.width(), c = img.channels(), r = ksize / 2;
        const auto& in = detail::pixels(img);
        const auto& to = detail::pixels(out);
        if (ksize <= median_sort_limit) {
            const std::string options = "-DKSIZE=" + std::to_string(ksize);
            if (!detail::run_tiled(detail::kernel(img, "median_tiled", options), *img.context(), h, w, c, r, r, 1,
                                   in, to, detail::i64(h), detail::i64(w), detail::i64(c))) {
                detail::kernel(img, "median", options).run(img.size(), in, to, detail::i64(h), detail::i64(w),
                                                           detail::i64(c));
            }
        } else if (!detail::run_tiled(detail::kernel(img, "median_select_tiled"), *img.context(), h, w, c, r, r, 1,
                                      in, to, detail::i64(h), detail::i64(w), detail::i64(c), detail::i64(ksize))) {
            detail::kernel(img, "median_select").run(img.size(), in, to, detail::i64(h), detail::i64(w),
                                                     detail::i64(c), detail::i64(ksize));
        }
        return out;
    }

    cl_image bilateral_filter(const cl_image& img, std::size_t diameter, double sigma_color, double sigma_space,
                              border_mode border) {
        if (!(sigma_color > 0.0)) log::raise<log::code::sigma_invalid>("bilateral_filter()", "sigma_color", sigma_color);
        if (!(sigma_space > 0.0)) log::raise<log::code::sigma_invalid>("bilateral_filter()", "sigma_space", sigma_space);
        const std::size_t radius = std::max<std::size_t>(
            1, diameter == 0 ? static_cast<std::size_t>(std::lround(sigma_space * 1.5)) : diameter / 2);
        warn_large(img, 2 * radius + 1, "bilateral_filter()");

        const auto r = static_cast<std::ptrdiff_t>(radius);
        const double space_coeff = -0.5 / (sigma_space * sigma_space);
        std::vector<float> spatial;
        for (std::ptrdiff_t dy = -r; dy <= r; ++dy) {
            for (std::ptrdiff_t dx = -r; dx <= r; ++dx) {
                const std::ptrdiff_t d2 = dy * dy + dx * dx;
                spatial.push_back(d2 > r * r ? -1.0f
                                             : static_cast<float>(std::exp(static_cast<double>(d2) * space_coeff)));
            }
        }
        cl_image out = detail::like(img);
        const weights window(img.context(), spatial);
        const auto apply = [&](const auto& run) {
            run(detail::pixels(img), detail::pixels(out), window, detail::i64(img.height()),
                detail::i64(img.width()), detail::i64(img.channels()), detail::i64(radius),
                static_cast<float>(-0.5 / (sigma_color * sigma_color)), detail::mode_of(border));
        };
        bool tiled = false;
        apply([&](const auto&... args) {
            tiled = detail::run_tiled(detail::kernel(img, "bilateral_tiled"), *img.context(), img.height(),
                                      img.width(), 1, radius, radius, img.channels(), args...);
        });
        if (!tiled) {
            apply([&](const auto&... args) {
                detail::kernel(img, "bilateral").run(img.height() * img.width(), args...);
            });
        }
        return out;
    }
}
#endif
