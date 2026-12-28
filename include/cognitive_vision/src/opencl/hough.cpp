// Hough transforms: voting on the device (needs cl_khr_fp64 to round like the CPU; without it the CPU
// function runs on a downloaded copy), peaks and segments on the host with the CPU code.

#include <vector>

#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include "image_processing/feature/hough_steps.hpp"
#include "opencl/kernels.hpp"
#include <cognitive_vision/image_processing/feature/hough.hpp>
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::feature {
    namespace {
        using counts = device::opencl::buffer<cl_uint>;
        constexpr const char* fp64 = "-DCOGNITIVE_FP64";

        void require_mask(const cl_image& edges, const char* where) {
            if (edges.channels() != 1) log::raise<log::code::image_channels>(where, edges.channels(), where, 1);
        }
    }

    std::vector<hough_line> hough_lines(const cl_image& edges, const hough_line_params& p) {
        detail::check_hough_lines(p);
        require_mask(edges, "hough_lines()");
        if (!detail::has_fp64(*edges.context())) return hough_lines(edges.download(), p);

        const std::size_t h = edges.height(), w = edges.width();
        const detail::hough_space space = detail::make_hough_space(h, w, p);
        counts acc(edges.context(), space.n_theta * space.n_rho);
        acc.fill(0, acc.size(), 0u);
        detail::kernel(edges, "hough_vote", fp64).run(
            h * w, detail::pixels(edges), acc, device::opencl::buffer<double>(edges.context(), space.cos_t),
            device::opencl::buffer<double>(edges.context(), space.sin_t), detail::i64(w), detail::i64(space.n_theta),
            detail::i64(space.n_rho), static_cast<cl_long>(space.rho_max), p.rho_resolution);
        const std::vector<cl_uint> host = acc.read();
        return detail::line_peaks(host.data(), space, p);
    }

    std::vector<line_segment> hough_segments(const cl_image& edges, const hough_segment_params& p) {
        detail::check_hough_segments(p);
        const hough_line_params line_params{p.rho_resolution, p.theta_resolution, p.threshold, 0};
        const std::vector<hough_line> lines = hough_lines(edges, line_params);

        const image mask = edges.download();
        const auto access = detail::read_pixels(mask);
        std::vector<std::uint8_t> bits(mask.size());
        for (std::size_t i = 0; i < bits.size(); ++i) bits[i] = access.data()[i] > 0.0f ? 1 : 0;
        return detail::walk_segments(bits, edges.height(), edges.width(), lines, p);
    }

    std::vector<circle> hough_circles(const cl_image& img, std::size_t min_radius, std::size_t max_radius,
                                      const hough_circle_params& p) {
        detail::check_hough_circles(min_radius, max_radius, p);
        if (!detail::has_fp64(*img.context())) return hough_circles(img.download(), min_radius, max_radius, p);

        const cl_image gray = color::to_grayscale(img);
        const std::size_t h = gray.height(), w = gray.width();
        const image mask = edge::canny(gray, p.canny_threshold / 2.0, p.canny_threshold).download();
        const image gx = edge::sobel_x(gray, border_mode::replicate).download();
        const image gy = edge::sobel_y(gray, border_mode::replicate).download();
        const std::vector<detail::circle_vote> votes = detail::circle_votes(
            detail::read_pixels(mask).data(), detail::read_pixels(gx).data(), detail::read_pixels(gy).data(), h, w);
        if (votes.empty()) return {};

        std::vector<double> flat;
        flat.reserve(4 * votes.size());
        for (const detail::circle_vote& v : votes) flat.insert(flat.end(), {v.x, v.y, v.ux, v.uy});
        const device::opencl::buffer<double> device_votes(img.context(), flat);

        counts acc(img.context(), h * w), rows(img.context(), h * w), box(img.context(), h * w);
        std::vector<detail::circle_candidate> found;
        for (std::size_t radius = min_radius; radius <= max_radius; ++radius) {
            acc.fill(0, acc.size(), 0u);
            detail::kernel(img, "circle_vote", fp64).run(2 * votes.size(), device_votes, acc, detail::i64(h),
                                                         detail::i64(w), static_cast<double>(radius));
            detail::kernel(img, "box5", fp64).run(h * w, acc, rows, detail::i64(h), detail::i64(w), cl_int{0});
            detail::kernel(img, "box5", fp64).run(h * w, rows, box, detail::i64(h), detail::i64(w), cl_int{1});
            const std::vector<cl_uint> sums = box.read();
            detail::circle_peaks(sums.data(), h, w, radius, p, found);
        }
        return detail::choose_circles(found, min_radius, p);
    }
}
#endif
