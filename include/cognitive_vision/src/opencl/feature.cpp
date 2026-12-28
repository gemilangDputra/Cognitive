// Canny and the corner detectors: pixel work on the device, hysteresis and corner picking on the host
// (the same code as the CPU functions).

#include <vector>

#include "detail/checks.hpp"
#include "image_processing/edge/hysteresis.hpp"
#include "image_processing/feature/corner_pick.hpp"
#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::edge {
    cl_image canny(const cl_image& img, double low_threshold, double high_threshold, bool l2_gradient) {
        if (!(low_threshold >= 0.0) || !(high_threshold >= low_threshold)) {
            log::raise<log::code::canny_thresholds>("canny()", low_threshold, high_threshold);
        }
        const cl_image gray = color::to_grayscale(img);
        const std::size_t h = gray.height(), w = gray.width();
        const cl_image gx = sobel_x(gray, border_mode::replicate);
        const cl_image gy = sobel_y(gray, border_mode::replicate);

        const cl_image magnitude = detail::like(gray);
        detail::kernel(gray, "canny_magnitude").run(gray.size(), detail::pixels(gx), detail::pixels(gy),
                                                    detail::pixels(magnitude), static_cast<cl_int>(l2_gradient));
        device::opencl::buffer<cl_uchar> state(gray.context(), h * w);
        detail::kernel(gray, "canny_thin").run(
            h * w, detail::pixels(gx), detail::pixels(gy), detail::pixels(magnitude), state, detail::i64(h),
            detail::i64(w), static_cast<float>(low_threshold), static_cast<float>(high_threshold));

        std::vector<cl_uchar> host = state.read();
        detail::canny_hysteresis(host, h, w);
        state.write(host);
        cl_image out = detail::like(gray);
        detail::kernel(gray, "canny_mask").run(out.size(), state, detail::pixels(out));
        return out;
    }
}

namespace cognitive::vision::feature {
    namespace {
        struct structure {
            cl_image a, b, c;   // averaged gx*gx, gy*gy, gx*gy
        };

        structure structure_tensor(const cl_image& img, std::size_t block_size, border_mode border, const char* where) {
            detail::require_odd(block_size, where);
            const cl_image gray = color::to_grayscale(img);
            const cl_image gx = edge::sobel_x(gray, border), gy = edge::sobel_y(gray, border);
            const cl_image a = detail::like(gray), b = detail::like(gray), c = detail::like(gray);
            detail::kernel(gray, "structure_products").run(
                gray.size(), detail::pixels(gx), detail::pixels(gy), detail::pixels(a), detail::pixels(b),
                detail::pixels(c), 1.0f / 1020.0f);
            return {filter::box_blur(a, block_size, border), filter::box_blur(b, block_size, border),
                    filter::box_blur(c, block_size, border)};
        }
    }

    cl_image harris_response(const cl_image& img, std::size_t block_size, double k, border_mode border) {
        if (!(k >= 0.0)) log::raise<log::code::sigma_invalid>("harris_response()", "k (at least 0)", k);
        const structure s = structure_tensor(img, block_size, border, "harris_response()");
        cl_image out = detail::like(s.a);
        detail::kernel(img, "harris").run(out.size(), detail::pixels(s.a), detail::pixels(s.b), detail::pixels(s.c),
                                          detail::pixels(out), static_cast<float>(k));
        return out;
    }

    cl_image shi_tomasi_response(const cl_image& img, std::size_t block_size, border_mode border) {
        const structure s = structure_tensor(img, block_size, border, "shi_tomasi_response()");
        cl_image out = detail::like(s.a);
        detail::kernel(img, "shi_tomasi").run(out.size(), detail::pixels(s.a), detail::pixels(s.b),
                                              detail::pixels(s.c), detail::pixels(out));
        return out;
    }

    std::vector<corner> harris_corners(const cl_image& img, const corner_params& params) {
        const cl_image response = harris_response(img, params.block_size, params.k, params.border);
        return detail::pick_corners(response.download(), params, "harris_corners()");
    }

    std::vector<corner> shi_tomasi_corners(const cl_image& img, const corner_params& params) {
        const cl_image response = shi_tomasi_response(img, params.block_size, params.border);
        return detail::pick_corners(response.download(), params, "shi_tomasi_corners()");
    }
}
#endif
