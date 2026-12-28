#include <cmath>
#include <vector>

#include "image_processing/geometry/remap.hpp"
#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::geometry {
    namespace {
        template<class Coord>
        void run_remap(const cl_image& img, cl_image& out, const detail::inverse_map& map, interpolation method,
                       border_mode border, float border_value, const char* options) {
            const device::opencl::buffer<Coord> matrix(img.context(), std::vector<Coord>(map.a, map.a + 9));
            detail::kernel(img, "remap", options).run(
                out.size(), detail::pixels(img), detail::pixels(out), matrix, static_cast<cl_int>(map.perspective),
                detail::i64(img.height()), detail::i64(img.width()), detail::i64(img.channels()),
                detail::i64(out.width()), static_cast<cl_int>(method), detail::mode_of(border), border_value);
        }

        cl_image remap(const cl_image& img, const detail::inverse_map& map, std::size_t out_h, std::size_t out_w,
                       interpolation method, border_mode border, float border_value) {
            if (out_h == 0 || out_w == 0) log::raise<log::code::target_size>("warp", out_h, out_w);
            cl_image out = cl_image::empty_on(img.context(), out_h, out_w, img.channels());
            // double coordinates, as on the CPU, when the device has them
            if (detail::has_fp64(*img.context())) {
                run_remap<double>(img, out, map, method, border, border_value, "-DCOGNITIVE_FP64");
            } else {
                run_remap<float>(img, out, map, method, border, border_value, "");
            }
            return out;
        }

        /// The `gather` kernel: `op` says which input pixel every output pixel reads.
        cl_image gather(const cl_image& img, std::size_t out_h, std::size_t out_w, cl_int op, std::size_t oy = 0,
                        std::size_t ox = 0) {
            cl_image out = cl_image::empty_on(img.context(), out_h, out_w, img.channels());
            detail::kernel(img, "gather").run(
                out.size(), detail::pixels(img), detail::pixels(out), detail::i64(img.height()),
                detail::i64(img.width()), detail::i64(img.channels()), detail::i64(out_w), op, detail::i64(oy),
                detail::i64(ox));
            return out;
        }
    }

    cl_image crop(const cl_image& img, std::size_t y, std::size_t x, std::size_t height, std::size_t width) {
        const bool fits = height > 0 && width > 0 && y <= img.height() && x <= img.width() &&
                          height <= img.height() - y && width <= img.width() - x;
        if (!fits) log::raise<log::code::image_region>("crop()", y, x, height, width, img.height(), img.width());
        return gather(img, height, width, 0, y, x);
    }

    cl_image flip_horizontal(const cl_image& img) { return gather(img, img.height(), img.width(), 1); }
    cl_image flip_vertical(const cl_image& img) { return gather(img, img.height(), img.width(), 2); }

    cl_image rotate90(const cl_image& img, int quarter_turns) {
        switch (((quarter_turns % 4) + 4) % 4) {
            case 1:  return gather(img, img.width(), img.height(), 3);
            case 2:  return gather(img, img.height(), img.width(), 4);
            case 3:  return gather(img, img.width(), img.height(), 5);
            default: return cl_image::from_tensor(img.data());
        }
    }

    cl_image rotate(const cl_image& img, double degrees, bool expand, interpolation method, border_mode border,
                    float border_value) {
        const detail::rotation_plan plan = detail::plan_rotation(img.height(), img.width(), degrees, expand);
        return warp_affine(img, plan.matrix, plan.height, plan.width, method, border, border_value);
    }

    cl_image translate(const cl_image& img, double dx, double dy, interpolation method, border_mode border,
                       float border_value) {
        const tensor<double> m({{1.0, 0.0, dx}, {0.0, 1.0, dy}});
        return warp_affine(img, m, img.height(), img.width(), method, border, border_value);
    }

    cl_image resize(const cl_image& img, std::size_t height, std::size_t width, interpolation method) {
        if (height == 0 || width == 0) log::raise<log::code::target_size>("resize()", height, width);
        const double sy = static_cast<double>(img.height()) / static_cast<double>(height);
        const double sx = static_cast<double>(img.width()) / static_cast<double>(width);
        const detail::inverse_map map{{sx, 0, 0.5 * sx - 0.5, 0, sy, 0.5 * sy - 0.5, 0, 0, 1}, false};
        return remap(img, map, height, width, method, border_mode::replicate, 0.0f);
    }

    cl_image scale(const cl_image& img, double fx, double fy, interpolation method) {
        const double nh = std::round(static_cast<double>(img.height()) * fy);
        const double nw = std::round(static_cast<double>(img.width()) * fx);
        if (!(fx > 0.0) || !(fy > 0.0) || !(nh >= 1.0) || !(nw >= 1.0) || nh > 1e9 || nw > 1e9) {
            log::raise<log::code::scale_invalid>("scale()", fx, fy, nh, nw);
        }
        return resize(img, static_cast<std::size_t>(nh), static_cast<std::size_t>(nw), method);
    }
    cl_image scale(const cl_image& img, double factor, interpolation method) {
        return scale(img, factor, factor, method);
    }

    cl_image warp_affine(const cl_image& img, const tensor<double>& matrix, std::size_t out_height,
                         std::size_t out_width, interpolation method, border_mode border, float border_value) {
        return remap(img, detail::warp_map(matrix, false, "warp_affine()"), out_height, out_width, method, border,
                     border_value);
    }
    cl_image warp_perspective(const cl_image& img, const tensor<double>& matrix, std::size_t out_height,
                              std::size_t out_width, interpolation method, border_mode border, float border_value) {
        return remap(img, detail::warp_map(matrix, true, "warp_perspective()"), out_height, out_width, method, border,
                     border_value);
    }
}
#endif
