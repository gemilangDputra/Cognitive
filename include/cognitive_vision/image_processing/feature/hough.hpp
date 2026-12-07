#pragma once

#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/feature/hough.hpp
 * @brief Hough transforms: `hough_lines`, `hough_segments`, `hough_circles`.
 *
 * Every edge pixel votes for the shapes that could pass through it; shapes with many votes exist.
 *
 *   hough_lines     votes in (rho, theta) space: the line `x cos(theta) + y sin(theta) = rho`.
 *                   Input: an edge mask (1 channel, non-zero = edge), for instance from `edge::canny`.
 *   hough_segments  the lines, cut into the stretches where edge pixels really lie (gaps up to
 *                   `max_gap` are bridged). Deterministic: the same input gives the same segments.
 *   hough_circles   votes for centres along the gradient direction of every edge pixel, once per
 *                   radius. Input: any picture (it runs `edge::canny` itself); blur noisy input first.
 *
 * Results are sorted strongest first. Neighbouring accumulator cells of one shape are merged: a line
 * is reported once, a circle once per `min_distance`.
 */

namespace cognitive::vision::feature {
    /// Lines in an edge mask. The mask has 1 channel (E0903); `params` resolutions must be > 0 (E0907).
    /// `theta` is in [0, 180): the accumulator does not wrap, so a line near 0 / 180 degrees can appear twice.
    std::vector<hough_line> hough_lines(const image& edges, const hough_line_params& params = {});

    /// Line segments in an edge mask (same input rules as `hough_lines`).
    std::vector<line_segment> hough_segments(const image& edges, const hough_segment_params& params = {});

    /// Circles with a radius between `min_radius` and `max_radius` pixels (inclusive, 1 <= min <= max: E0929).
    std::vector<circle> hough_circles(const image& img, std::size_t min_radius, std::size_t max_radius,
                                      const hough_circle_params& params = {});
}
