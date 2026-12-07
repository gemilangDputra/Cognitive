#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>

using namespace vt;
using namespace cognitive::vision::filter;
using namespace cognitive::vision::edge;

namespace {
    image vertical_step() {   // columns 0-1 black, 2-4 value 100
        image img(5, 5, 1);
        for (std::size_t y = 0; y < 5; ++y)
            for (std::size_t x = 2; x < 5; ++x) img.data()(y, x, 0) = 100.0f;
        return img;
    }

    image white_square() {   // 32x32 black, white square rows/columns 10..21
        image img(32, 32, 1);
        for (std::size_t y = 10; y <= 21; ++y)
            for (std::size_t x = 10; x <= 21; ++x) img.data()(y, x, 0) = 255.0f;
        return img;
    }
}

int main() {
    // ---- derivatives ------------------------------------------------------------------
    const image gx = sobel_x(vertical_step());
    const float expected_row[5] = {0, 400, 400, 0, 0};   // (100 * 4) on the two columns next to the edge
    for (std::size_t x = 0; x < 5; ++x) CHECK_NEAR(gx.at(2, x), expected_row[x], 1e-3);
    CHECK_NEAR(max_diff(sobel_y(vertical_step()), image::full(5, 5, 1, 0.0f)), 0.0, 1e-3);

    image horizontal(5, 5, 1);   // rows 0-1 black, rows 2-4 value 100
    for (std::size_t y = 2; y < 5; ++y)
        for (std::size_t x = 0; x < 5; ++x) horizontal.data()(y, x, 0) = 100.0f;
    CHECK_NEAR(sobel_y(horizontal).at(1, 2), 400.0, 1e-3);   // grows downwards: positive
    CHECK_NEAR(sobel_x(horizontal).at(1, 2), 0.0, 1e-3);

    CHECK_NEAR(scharr_x(vertical_step()).at(2, 1), 1600.0, 1e-2);   // 100 * (3 + 10 + 3)
    CHECK_NEAR(scharr_y(horizontal).at(1, 2), 1600.0, 1e-2);

    const image magnitude = gradient_magnitude(vt::gray({{3.0f}}), vt::gray({{4.0f}}));
    CHECK_NEAR(magnitude.at(0, 0), 5.0, 1e-5);
    CHECK_THROWS(gradient_magnitude(image(2, 2, 1), image(2, 3, 1)), std::invalid_argument);
    CHECK_THROWS(gradient_magnitude(image(2, 2, 1), image(2, 2, 3)), std::invalid_argument);
    CHECK_NEAR(sobel(vertical_step()).at(2, 1), 400.0, 1e-3);
    CHECK_NEAR(sobel(vertical_step()).at(2, 4), 0.0, 1e-3);

    // colour input keeps its channels in the derivative filters
    const image picture = pattern(6, 7);
    CHECK_EQ(sobel_x(picture).channels(), std::size_t{3});
    CHECK_EQ(sobel(picture).channels(), std::size_t{3});

    // ---- laplacian --------------------------------------------------------------------
    CHECK_NEAR(max_diff(laplacian(image::full(6, 6, 1, 50.0f)), image::full(6, 6, 1, 0.0f)), 0.0, 1e-4);
    image dot(5, 5, 1);
    dot.data()(2, 2, 0) = 10.0f;
    const image second = laplacian(dot);
    CHECK_NEAR(second.at(2, 2), -40.0, 1e-4);
    CHECK_NEAR(second.at(1, 2), 10.0, 1e-4);
    CHECK_NEAR(second.at(2, 3), 10.0, 1e-4);
    CHECK_NEAR(second.at(1, 1), 0.0, 1e-4);

    // ---- canny ------------------------------------------------------------------------
    const image edges = canny(white_square(), 50, 150);
    CHECK_EQ(edges.channels(), std::size_t{1});
    CHECK(edges.height() == 32 && edges.width() == 32);
    std::size_t on = 0, off = 0, misplaced = 0;
    for (std::size_t y = 0; y < 32; ++y) {
        for (std::size_t x = 0; x < 32; ++x) {
            const float v = edges.at(y, x);
            if (v == 255.0f) {
                ++on;
                // every edge pixel lies on the boundary of the square (within one pixel)
                const bool near_border_x = (x >= 9 && x <= 11) || (x >= 20 && x <= 22);
                const bool near_border_y = (y >= 9 && y <= 11) || (y >= 20 && y <= 22);
                const bool inside_x = x >= 9 && x <= 22, inside_y = y >= 9 && y <= 22;
                if (!((near_border_x && inside_y) || (near_border_y && inside_x))) ++misplaced;
            } else if (v == 0.0f) {
                ++off;
            }
        }
    }
    CHECK_EQ(on + off, std::size_t{32 * 32});   // a pure mask: only 0 and 255
    CHECK(on > 30);
    CHECK_EQ(misplaced, std::size_t{0});
    CHECK_EQ(edges.at(16, 16), 0.0f);   // the inside of the square is not an edge
    CHECK_EQ(edges.at(2, 2), 0.0f);     // neither is the background

    std::size_t across_row = 0, across_column = 0;   // thinning: one pixel per edge crossing
    for (std::size_t i = 0; i < 32; ++i) {
        if (edges.at(16, i) == 255.0f) ++across_row;
        if (edges.at(i, 16) == 255.0f) ++across_column;
    }
    CHECK_EQ(across_row, std::size_t{2});
    CHECK_EQ(across_column, std::size_t{2});

    CHECK_EQ(count_value(canny(image::full(16, 16, 1, 80.0f), 50, 150), 0.0f), std::size_t{256});   // nothing to find
    CHECK_EQ(canny(gaussian_blur(pattern(20, 20), 3, 1.0), 40, 120, true).channels(), std::size_t{1});   // colour, L2

    // hysteresis: a weak edge survives only when it touches a strong one
    image faint(9, 9, 1);   // contrast 40 on the left half, 100 on a connected part
    for (std::size_t y = 0; y < 9; ++y)
        for (std::size_t x = 4; x < 9; ++x) faint.data()(y, x, 0) = (y < 5) ? 100.0f : 40.0f;
    const std::size_t connected = count_value(canny(faint, 100, 300), 255.0f);   // weak part connects to strong
    const std::size_t strong_only = count_value(canny(faint, 300, 300), 255.0f);
    CHECK(connected > strong_only);

    CHECK_THROWS(canny(white_square(), 150, 50), std::invalid_argument);
    CHECK_THROWS(canny(white_square(), -1, 50), std::invalid_argument);
    CHECK_THROWS(canny(image(4, 4, 2), 10, 20), std::invalid_argument);

    // ---- laplacian kernels, Laplacian of Gaussian, Scharr magnitude, direction -----------------------------------
    {
        image dot5(5, 5, 1);
        dot5.data()(2, 2, 0) = 10.0f;
        const image eight = laplacian(dot5, laplacian_kernel::eight_neighbour);
        CHECK_NEAR(eight.at(2, 2), -80.0, 1e-4);
        CHECK_NEAR(eight.at(1, 1), 10.0, 1e-4);   // a diagonal neighbour sees the dot
        CHECK_NEAR(laplacian(dot5, laplacian_kernel::four_neighbour).at(1, 1), 0.0, 1e-4);
        CHECK_NEAR(max_diff(laplacian(dot5, laplacian_kernel::four_neighbour), laplacian(dot5)), 0.0, 0.0);

        const image noisy = pattern(9, 9);
        const image log_image = laplacian_of_gaussian(noisy, 3, 1.0);
        CHECK_NEAR(max_diff(log_image, laplacian(gaussian_blur(noisy, 3, 1.0))), 0.0, 1e-3);
        CHECK_NEAR(max_diff(laplacian_of_gaussian(image::full(7, 7, 1, 80.0f)), image::full(7, 7, 1, 0.0f)), 0.0, 1e-3);

        CHECK_NEAR(max_diff(scharr(vertical_step()), gradient_magnitude(scharr_x(vertical_step()), scharr_y(vertical_step()))),
                   0.0, 1e-3);

        const image direction = gradient_direction(vt::gray({{1.0f, 0.0f, -1.0f, 0.0f}}), vt::gray({{0.0f, 1.0f, 0.0f, -1.0f}}));
        CHECK_NEAR(direction.at(0, 0), 0.0, 1e-4);
        CHECK_NEAR(direction.at(0, 1), 90.0, 1e-4);
        CHECK_NEAR(direction.at(0, 2), 180.0, 1e-4);
        CHECK_NEAR(direction.at(0, 3), -90.0, 1e-4);
        CHECK_THROWS(gradient_direction(image(2, 2, 1), image(2, 3, 1)), std::invalid_argument);
    }

    return test::exit_code();
}
