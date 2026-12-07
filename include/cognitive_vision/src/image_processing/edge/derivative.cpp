#include <cmath>
#include <initializer_list>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/unary_math.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>

namespace cognitive::vision::edge {
    namespace {
        image separable(const image& img, std::initializer_list<float> kx, std::initializer_list<float> ky,
                        border_mode border) {
            return filter::filter_separable(img, tensor<float>(kx), tensor<float>(ky), border);
        }
    }

    image sobel_x(const image& img, border_mode border) { return separable(img, {-1, 0, 1}, {1, 2, 1}, border); }
    image sobel_y(const image& img, border_mode border) { return separable(img, {1, 2, 1}, {-1, 0, 1}, border); }
    image scharr_x(const image& img, border_mode border) { return separable(img, {-1, 0, 1}, {3, 10, 3}, border); }
    image scharr_y(const image& img, border_mode border) { return separable(img, {3, 10, 3}, {-1, 0, 1}, border); }

    image laplacian(const image& img, border_mode border) {
        const tensor<float> kernel({{0.f, 1.f, 0.f}, {1.f, -4.f, 1.f}, {0.f, 1.f, 0.f}});
        return filter::filter_2d(img, kernel, border);
    }

    image laplacian(const image& img, laplacian_kernel kind, border_mode border) {
        if (kind == laplacian_kernel::four_neighbour) return laplacian(img, border);
        const tensor<float> kernel({{1.f, 1.f, 1.f}, {1.f, -8.f, 1.f}, {1.f, 1.f, 1.f}});
        return filter::filter_2d(img, kernel, border);
    }

    image laplacian_of_gaussian(const image& img, std::size_t ksize, double sigma, border_mode border) {
        return laplacian(filter::gaussian_blur(img, ksize, sigma, border), border);
    }

    image gradient_direction(const image& gx, const image& gy) {
        if (!same_size(gx, gy)) {
            log::raise<log::code::image_size_mismatch>("gradient_direction()", gx.height(), gx.width(), gy.height(),
                                                       gy.width());
        }
        detail::require_channels(gy, "gradient_direction()", gx.channels());
        image out(gx.height(), gx.width(), gx.channels());
        const auto x_access = detail::read_pixels(gx);
        const auto y_access = detail::read_pixels(gy);
        auto out_access = detail::write_pixels(out);
        const float* px = x_access.data();
        const float* py = y_access.data();
        float* dst = out_access.data();
        constexpr float degrees = 57.29577951308232f;
        for (std::size_t i = 0; i < gx.size(); ++i) dst[i] = std::atan2(py[i], px[i]) * degrees;
        return out;
    }

    image gradient_magnitude(const image& gx, const image& gy) {
        if (!same_size(gx, gy)) {
            log::raise<log::code::image_size_mismatch>("gradient_magnitude()", gx.height(), gx.width(), gy.height(),
                                                       gy.width());
        }
        detail::require_channels(gy, "gradient_magnitude()", gx.channels());
        return image::from_tensor((gx.data() * gx.data() + gy.data() * gy.data()).sqrt());
    }

    image sobel(const image& img, border_mode border) {
        return gradient_magnitude(sobel_x(img, border), sobel_y(img, border));
    }

    image scharr(const image& img, border_mode border) {
        return gradient_magnitude(scharr_x(img, border), scharr_y(img, border));
    }
}
