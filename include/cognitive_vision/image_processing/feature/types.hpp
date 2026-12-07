#pragma once

#include <cstddef>

#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/feature/types.hpp
 * @brief Results and parameters of the feature detectors (corners, Hough transforms).
 *
 * (Plain data on purpose: no `image` here, so `image.hpp` can use them.)
 * Coordinates: x to the right, y downwards, the centre of the top-left pixel is (0, 0).
 */

namespace cognitive::vision::feature {
    // ---- corners (harris.hpp) --------------------------------------------------------

    /// A detected corner.
    struct corner {
        std::size_t x = 0;
        std::size_t y = 0;
        float response = 0.0f;   ///< the corner response at (x, y): larger is a stronger corner
    };

    struct corner_params {
        std::size_t block_size = 3;       ///< the window the gradient products are averaged over (odd)
        double k = 0.04;                  ///< Harris only: `det - k * trace^2`, usually 0.04 to 0.06
        double quality_level = 0.01;      ///< a corner needs at least this fraction of the strongest response (0..1)
        std::size_t min_distance = 5;     ///< corners closer than this (pixels) to a stronger one are dropped
        std::size_t max_corners = 0;      ///< keep only the strongest N (0 = all)
        border_mode border = border_mode::reflect;
    };

    // ---- Hough transforms (hough.hpp) ---------------------------------------------------

    /// A line `x * cos(theta) + y * sin(theta) = rho` (the form of OpenCV's `HoughLines`).
    struct hough_line {
        double rho = 0.0;        ///< signed distance from the origin (pixels)
        double theta = 0.0;      ///< direction of the normal, degrees in [0, 180)
        std::size_t votes = 0;   ///< edge pixels on the line
    };

    struct hough_line_params {
        double rho_resolution = 1.0;      ///< accumulator step for rho (pixels)
        double theta_resolution = 1.0;    ///< accumulator step for theta (degrees)
        std::size_t threshold = 100;      ///< minimum votes
        std::size_t max_lines = 0;        ///< keep only the strongest N (0 = all)
    };

    /// A line segment between two end points.
    struct line_segment {
        double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0;
    };

    struct hough_segment_params {
        double rho_resolution = 1.0;
        double theta_resolution = 1.0;
        std::size_t threshold = 50;       ///< minimum votes of the underlying line
        double min_length = 30.0;         ///< shorter segments are dropped (pixels)
        double max_gap = 10.0;            ///< edge pixels on one line closer than this are joined (pixels)
        std::size_t max_segments = 0;     ///< keep only the first N (0 = all)
    };

    /// A circle.
    struct circle {
        double x = 0.0;
        double y = 0.0;
        double radius = 0.0;
        std::size_t votes = 0;
    };

    struct hough_circle_params {
        double canny_threshold = 100.0;   ///< the upper Canny threshold of the edge map (the lower is half of it)
        double vote_ratio = 0.5;          ///< fraction of the circumference (2 pi r) that must vote for the centre (0..1]
        double min_distance = 0.0;        ///< circles closer than this (centres and radii) are merged (0 = min_radius)
        std::size_t max_circles = 0;      ///< keep only the strongest N (0 = all)
    };
}
