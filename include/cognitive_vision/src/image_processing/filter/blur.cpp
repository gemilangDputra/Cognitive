#include <algorithm>
#include <cmath>
#include <vector>

#include <cognitive/kernel/native/parallel.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/unary_math.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include "image_processing/filter/window.hpp"
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/filter/kernel.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>

namespace cognitive::vision::filter {
    image box_blur(const image& img, std::size_t ksize, border_mode border) {
        detail::require_odd(ksize, "box_blur()");
        detail::warn_large_kernel(img, ksize, "box_blur()");
        const tensor<float> k = tensor<float>::full({ksize}, 1.0f / static_cast<float>(ksize));
        return filter_separable(img, k, k, border);
    }

    image gaussian_blur(const image& img, std::size_t ksize, double sigma, border_mode border) {
        if (ksize == 0) {
            if (!(sigma > 0.0)) log::raise<log::code::sigma_invalid>("gaussian_blur()", "sigma (when ksize is 0)", sigma);
            ksize = 2 * static_cast<std::size_t>(std::ceil(3.0 * sigma)) + 1;
        }
        detail::require_odd(ksize, "gaussian_blur()");
        detail::warn_large_kernel(img, ksize, "gaussian_blur()");
        const tensor<float> k = gaussian_kernel(ksize, sigma);
        return filter_separable(img, k, k, border);
    }

    image median_blur(const image& img, std::size_t ksize) {
        detail::require_odd(ksize, "median_blur()");
        if (ksize == 1) return img.clone();
        detail::warn_large_kernel(img, ksize, "median_blur()");

        const std::size_t r = ksize / 2, h = img.height(), w = img.width(), c = img.channels();
        const image padded = pad(img, r, border_mode::reflect);
        const std::size_t pw = padded.width();
        image out(h, w, c);

        const auto in_access = detail::read_pixels(padded);
        auto out_access = detail::write_pixels(out);
        const float* in = in_access.data();
        float* dst = out_access.data();
        const std::size_t count = ksize * ksize;

        cognitive::detail::parallel_for(h, 8, [&](std::size_t begin, std::size_t end) {
            std::vector<float> buffer(count);
            for (std::size_t y = begin; y < end; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    for (std::size_t k = 0; k < c; ++k) {
                        std::size_t n = 0;
                        for (std::size_t i = 0; i < ksize; ++i) {
                            const float* row = in + ((y + i) * pw + x) * c + k;
                            for (std::size_t j = 0; j < ksize; ++j) buffer[n++] = row[j * c];
                        }
                        std::nth_element(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(count / 2),
                                         buffer.end());
                        dst[(y * w + x) * c + k] = buffer[count / 2];
                    }
                }
            }
        });
        return out;
    }

    image bilateral_filter(const image& img, std::size_t diameter, double sigma_color, double sigma_space,
                           border_mode border) {
        if (!(sigma_color > 0.0)) log::raise<log::code::sigma_invalid>("bilateral_filter()", "sigma_color", sigma_color);
        if (!(sigma_space > 0.0)) log::raise<log::code::sigma_invalid>("bilateral_filter()", "sigma_space", sigma_space);

        const std::size_t radius = std::max<std::size_t>(
            1, diameter == 0 ? static_cast<std::size_t>(std::lround(sigma_space * 1.5)) : diameter / 2);
        detail::warn_large_kernel(img, 2 * radius + 1, "bilateral_filter()");

        const std::size_t h = img.height(), w = img.width(), c = img.channels();
        const image padded = pad(img, radius, border);
        const tensor<float> center = detail::window(padded.data(), radius, radius, h, w);

        const float color_coeff = static_cast<float>(-0.5 / (sigma_color * sigma_color));
        const double space_coeff = -0.5 / (sigma_space * sigma_space);

        tensor<float> sum = tensor<float>::zeros({h, w, c});
        tensor<float> total = tensor<float>::zeros({h, w, 1});
        const auto r = detail::as_signed(radius);
        for (std::ptrdiff_t dy = -r; dy <= r; ++dy) {
            for (std::ptrdiff_t dx = -r; dx <= r; ++dx) {
                const std::ptrdiff_t d2 = dy * dy + dx * dx;
                if (d2 > r * r) continue;   // circular window, like OpenCV
                const auto spatial = static_cast<float>(std::exp(static_cast<double>(d2) * space_coeff));

                const tensor<float> neighbour = detail::window(padded.data(), static_cast<std::size_t>(r + dy),
                                                       static_cast<std::size_t>(r + dx), h, w);
                // colour distance: sum of absolute channel differences, (h, w, 1)
                const tensor<float> distance = (neighbour - center).abs().sum(2, true);
                const tensor<float> weight = (distance * distance * color_coeff).exp() * spatial;
                sum += neighbour * weight;   // (h, w, c) * (h, w, 1)
                total += weight;
            }
        }
        return image::from_tensor(sum / total);
    }
}
