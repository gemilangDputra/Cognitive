#pragma once

// Private: the steps of the Hough transforms that both devices share (argument checks, peak finding,
// walking the segments, choosing circles). The voting is per device.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cognitive_vision/image_processing/feature/types.hpp>

namespace cognitive::vision::detail {
    /// The accumulator of `hough_lines`.
    struct hough_space {
        std::size_t n_theta = 0, n_rho = 0;
        std::ptrdiff_t rho_max = 0;
        std::vector<double> cos_t, sin_t;
    };

    struct circle_vote { double x, y, ux, uy; };
    struct circle_candidate { double x, y, radius, score; std::size_t votes; };

    void check_hough_lines(const feature::hough_line_params& params);
    void check_hough_segments(const feature::hough_segment_params& params);
    void check_hough_circles(std::size_t min_radius, std::size_t max_radius, const feature::hough_circle_params& params);

    hough_space make_hough_space(std::size_t height, std::size_t width, const feature::hough_line_params& params);
    std::vector<feature::hough_line> line_peaks(const std::uint32_t* acc, const hough_space& space,
                                                const feature::hough_line_params& params);
    /// `bits`: 1 on edge pixels; consumed.
    std::vector<feature::line_segment> walk_segments(std::vector<std::uint8_t>& bits, std::size_t height,
                                                     std::size_t width, const std::vector<feature::hough_line>& lines,
                                                     const feature::hough_segment_params& params);

    /// Every edge pixel of `mask` with the unit vector of its gradient.
    std::vector<circle_vote> circle_votes(const float* mask, const float* gx, const float* gy, std::size_t height,
                                          std::size_t width);
    /// Adds the local maxima of the 5x5 vote sums `box` of one radius to `found`.
    void circle_peaks(const std::uint32_t* box, std::size_t height, std::size_t width, std::size_t radius,
                      const feature::hough_circle_params& params, std::vector<circle_candidate>& found);
    std::vector<feature::circle> choose_circles(std::vector<circle_candidate>& found, std::size_t min_radius,
                                                const feature::hough_circle_params& params);
}
