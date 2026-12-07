#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>

using namespace vt;
using namespace cognitive::vision::feature;

namespace {
    image white_square() {   // 32x32 black, white square rows / columns 10..21
        image img(32, 32, 1);
        for (std::size_t y = 10; y <= 21; ++y)
            for (std::size_t x = 10; x <= 21; ++x) img.data()(y, x, 0) = 255.0f;
        return img;
    }

    double nearest(const std::vector<corner>& corners, double x, double y) {
        double best = 1e30;
        for (const corner& c : corners) best = std::min(best, std::hypot(double(c.x) - x, double(c.y) - y));
        return best;
    }

    double nearest_true_corner(const corner& c) {
        double best = 1e30;
        for (double ty : {10.0, 21.0})
            for (double tx : {10.0, 21.0}) best = std::min(best, std::hypot(double(c.x) - tx, double(c.y) - ty));
        return best;
    }

    image mask_with(std::size_t h, std::size_t w, auto&& on) {   // 255 where on(y, x)
        image out(h, w, 1);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x)
                if (on(y, x)) out.data()(y, x, 0) = 255.0f;
        return out;
    }
}

int main() {
    // ---- Harris / Shi-Tomasi ---------------------------------------------------------------------
    const image square = white_square();
    for (const bool harris : {true, false}) {
        const auto corners = harris ? harris_corners(square) : shi_tomasi_corners(square);
        CHECK(corners.size() >= 4);
        for (double ty : {10.0, 21.0})
            for (double tx : {10.0, 21.0}) CHECK(nearest(corners, tx, ty) <= 2.0);   // each real corner is found
        for (const corner& c : corners) CHECK(nearest_true_corner(c) <= 3.0);         // and nothing else
        for (std::size_t i = 1; i < corners.size(); ++i) CHECK(corners[i - 1].response >= corners[i].response);

        corner_params two;
        two.max_corners = 2;
        CHECK_EQ((harris ? harris_corners(square, two) : shi_tomasi_corners(square, two)).size(), std::size_t{2});
    }
    // a corner is strongly positive, a straight edge is not
    {
        const image response = harris_response(square);
        CHECK_EQ(response.channels(), std::size_t{1});
        CHECK(response.at(10, 10) > 0.0f);
        CHECK(response.at(10, 16) < 0.0f);   // on the top edge, far from the corners
        CHECK_NEAR(response.at(2, 2), 0.0, 1e-9);   // flat
        CHECK(shi_tomasi_response(square).at(10, 16) < shi_tomasi_response(square).at(10, 10));
    }
    CHECK(harris_corners(image::full(16, 16, 1, 90.0f)).empty());   // nothing to find in a flat picture
    CHECK_EQ(harris_response(pattern(8, 9)).channels(), std::size_t{1});   // colour input is converted
    {
        corner_params bad;
        bad.quality_level = 0.0;
        CHECK_THROWS(harris_corners(square, bad), std::invalid_argument);
        bad.quality_level = 1.5;
        CHECK_THROWS(harris_corners(square, bad), std::invalid_argument);
        corner_params even;
        even.block_size = 4;
        CHECK_THROWS(harris_corners(square, even), std::invalid_argument);
        CHECK_THROWS(harris_response(square, 3, -0.1), std::invalid_argument);
        CHECK_THROWS(harris_response(image(4, 4, 2)), std::invalid_argument);
    }

    // ---- Hough lines --------------------------------------------------------------------------------
    {
        const image vertical = mask_with(50, 50, [](std::size_t, std::size_t x) { return x == 20; });
        const auto lines = hough_lines(vertical, {.threshold = 40});
        CHECK(!lines.empty());
        CHECK_NEAR(lines[0].theta, 0.0, 1.0);
        CHECK_NEAR(lines[0].rho, 20.0, 1.0);
        CHECK(lines[0].votes >= 45);

        const image horizontal = mask_with(50, 50, [](std::size_t y, std::size_t) { return y == 30; });
        const auto h_lines = hough_lines(horizontal, {.threshold = 40});
        CHECK(!h_lines.empty());
        CHECK_NEAR(h_lines[0].theta, 90.0, 1.0);
        CHECK_NEAR(h_lines[0].rho, 30.0, 1.0);

        const image diagonal = mask_with(50, 50, [](std::size_t y, std::size_t x) { return y == x; });
        const auto d_lines = hough_lines(diagonal, {.threshold = 40});
        CHECK(!d_lines.empty());
        CHECK_NEAR(d_lines[0].theta, 135.0, 1.0);
        CHECK_NEAR(d_lines[0].rho, 0.0, 1.0);

        // two lines, strongest first, and max_lines
        const image cross = mask_with(60, 60, [](std::size_t y, std::size_t x) { return x == 15 || (y == 40 && x < 45); });
        const auto two = hough_lines(cross, {.threshold = 30});
        CHECK(two.size() >= 2);
        CHECK(two[0].votes >= two[1].votes);
        CHECK_EQ(hough_lines(cross, {.threshold = 30, .max_lines = 1}).size(), std::size_t{1});
        CHECK(hough_lines(image::full(20, 20, 1, 0.0f), {.threshold = 1}).empty());   // no edges, no lines

        CHECK_THROWS(hough_lines(image(8, 8, 3)), std::invalid_argument);
        CHECK_THROWS(hough_lines(vertical, {.rho_resolution = 0.0}), std::invalid_argument);
        CHECK_THROWS(hough_lines(vertical, {.theta_resolution = -1.0}), std::invalid_argument);
    }

    // ---- Hough segments: a gap longer than max_gap splits a line in two ------------------------------
    {
        const image dashed = mask_with(40, 90, [](std::size_t y, std::size_t x) {
            return y == 10 && ((x >= 5 && x <= 25) || (x >= 45 && x <= 70));
        });
        const auto segments = hough_segments(dashed, {.threshold = 15, .min_length = 15.0, .max_gap = 10.0});
        CHECK_EQ(segments.size(), std::size_t{2});
        if (segments.size() == 2) {
            for (const line_segment& s : segments) {
                CHECK_NEAR(s.y1, 10.0, 0.5);
                CHECK_NEAR(s.y2, 10.0, 0.5);
            }
            const double left = std::min(segments[0].x1, segments[0].x2), right = std::max(segments[0].x1, segments[0].x2);
            const bool first_is_long = right - left > 22.0;   // the strongest line comes first: the 26 pixel stretch
            CHECK(first_is_long);
        }
        // a large gap joins them again
        CHECK_EQ(hough_segments(dashed, {.threshold = 15, .min_length = 15.0, .max_gap = 25.0}).size(), std::size_t{1});
        // too short to count
        CHECK(hough_segments(dashed, {.threshold = 15, .min_length = 60.0, .max_gap = 10.0}).empty());
        CHECK_EQ(hough_segments(dashed, {.threshold = 15, .min_length = 15.0, .max_gap = 10.0, .max_segments = 1}).size(),
                 std::size_t{1});
        CHECK_THROWS(hough_segments(dashed, {.min_length = 0.0}), std::invalid_argument);
    }

    // ---- Hough circles -------------------------------------------------------------------------------
    {
        const image disk = mask_with(80, 100, [](std::size_t y, std::size_t x) {
            return std::hypot(double(x) - 50.0, double(y) - 40.0) <= 20.0;
        });
        const auto circles = hough_circles(disk, 15, 25);
        CHECK(!circles.empty());
        if (!circles.empty()) {
            CHECK_NEAR(circles[0].x, 50.0, 2.0);
            CHECK_NEAR(circles[0].y, 40.0, 2.0);
            CHECK_NEAR(circles[0].radius, 20.0, 2.0);
        }
        CHECK_EQ(circles.size(), std::size_t{1});   // neighbouring radii and cells are merged
        CHECK(hough_circles(image::full(40, 40, 1, 30.0f), 5, 10).empty());

        CHECK_THROWS(hough_circles(disk, 0, 10), std::invalid_argument);
        CHECK_THROWS(hough_circles(disk, 30, 10), std::invalid_argument);
        CHECK_THROWS(hough_circles(disk, 5, 10, {.vote_ratio = 0.0}), std::invalid_argument);
        CHECK_THROWS(hough_circles(disk, 5, 10, {.canny_threshold = 0.0}), std::invalid_argument);
    }

    return test::exit_code();
}
