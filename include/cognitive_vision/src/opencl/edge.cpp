#include <initializer_list>

#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::edge {
    namespace {
        cl_image separable(const cl_image& img, std::initializer_list<float> kx, std::initializer_list<float> ky,
                           border_mode border) {
            return filter::filter_separable(img, tensor<float>(kx), tensor<float>(ky), border);
        }
    }

    cl_image sobel_x(const cl_image& img, border_mode border) { return separable(img, {-1, 0, 1}, {1, 2, 1}, border); }
    cl_image sobel_y(const cl_image& img, border_mode border) { return separable(img, {1, 2, 1}, {-1, 0, 1}, border); }
    cl_image scharr_x(const cl_image& img, border_mode border) { return separable(img, {-1, 0, 1}, {3, 10, 3}, border); }
    cl_image scharr_y(const cl_image& img, border_mode border) { return separable(img, {3, 10, 3}, {-1, 0, 1}, border); }

    cl_image laplacian(const cl_image& img, border_mode border) {
        const tensor<float> kernel({{0.f, 1.f, 0.f}, {1.f, -4.f, 1.f}, {0.f, 1.f, 0.f}});
        return filter::filter_2d(img, kernel, border);
    }

    cl_image laplacian(const cl_image& img, laplacian_kernel kind, border_mode border) {
        if (kind == laplacian_kernel::four_neighbour) return laplacian(img, border);
        const tensor<float> kernel({{1.f, 1.f, 1.f}, {1.f, -8.f, 1.f}, {1.f, 1.f, 1.f}});
        return filter::filter_2d(img, kernel, border);
    }

    cl_image laplacian_of_gaussian(const cl_image& img, std::size_t ksize, double sigma, border_mode border) {
        return laplacian(filter::gaussian_blur(img, ksize, sigma, border), border);
    }

    cl_image gradient_direction(const cl_image& gx, const cl_image& gy) {
        if (gx.height() != gy.height() || gx.width() != gy.width()) {
            log::raise<log::code::image_size_mismatch>("gradient_direction()", gx.height(), gx.width(), gy.height(),
                                                       gy.width());
        }
        if (gx.channels() != gy.channels()) {
            log::raise<log::code::image_channels>("gradient_direction()", gy.channels(), "gradient_direction()",
                                                  gx.channels());
        }
        if (gx.context() != gy.context()) log::raise<log::code::device_mismatch>("gradient_direction()");
        cl_image out = detail::like(gx);
        detail::kernel(gx, "direction").run(gx.size(), detail::pixels(gx), detail::pixels(gy), detail::pixels(out));
        return out;
    }

    cl_image gradient_magnitude(const cl_image& gx, const cl_image& gy) {
        if (gx.height() != gy.height() || gx.width() != gy.width()) {
            log::raise<log::code::image_size_mismatch>("gradient_magnitude()", gx.height(), gx.width(), gy.height(),
                                                       gy.width());
        }
        if (gx.channels() != gy.channels()) {
            log::raise<log::code::image_channels>("gradient_magnitude()", gy.channels(), "gradient_magnitude()",
                                                  gx.channels());
        }
        if (gx.context() != gy.context()) log::raise<log::code::device_mismatch>("gradient_magnitude()");
        cl_image out = detail::like(gx);
        detail::kernel(gx, "magnitude").run(gx.size(), detail::pixels(gx), detail::pixels(gy), detail::pixels(out));
        return out;
    }

    cl_image sobel(const cl_image& img, border_mode border) {
        return gradient_magnitude(sobel_x(img, border), sobel_y(img, border));
    }
    cl_image scharr(const cl_image& img, border_mode border) {
        return gradient_magnitude(scharr_x(img, border), scharr_y(img, border));
    }
}
#endif
