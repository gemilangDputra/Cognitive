#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>
#include <cognitive_vision/image_processing/geometry/matrix.hpp>
#include <cognitive_vision/image_processing/geometry/warp.hpp>
#include <cognitive_vision/image_processing/geometry/resize.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image_processing/geometry/translate.hpp>
#include <cognitive_vision/image_processing/geometry/flip.hpp>
#include <cognitive_vision/image_processing/geometry/crop.hpp>

using namespace vt;
using namespace cognitive::vision::geometry;

namespace {
    /// Applies a 3x3 (or 2x3) matrix to a point with tensor mathematics.
    point apply(const tensor<double>& m, point p) {
        const double x = m.at({0, 0}) * p.x + m.at({0, 1}) * p.y + m.at({0, 2});
        const double y = m.at({1, 0}) * p.x + m.at({1, 1}) * p.y + m.at({1, 2});
        const double d = m.shape()[0] == 3 ? m.at({2, 0}) * p.x + m.at({2, 1}) * p.y + m.at({2, 2}) : 1.0;
        return {x / d, y / d};
    }

    image ramp(std::size_t w) {
        image img(1, w, 1);
        for (std::size_t x = 0; x < w; ++x) img.data()(0, x, 0) = 10.0f * static_cast<float>(x);
        return img;
    }
}

int main() {
    const image picture = pattern(6, 8);

    // ---- resize / scale ---------------------------------------------------------------
    CHECK_NEAR(max_diff(resize(picture, 6, 8), picture), 0.0, 1e-4);   // same size: nothing moves
    CHECK_NEAR(max_diff(resize(picture, 6, 8, interpolation::nearest), picture), 0.0, 0.0);
    CHECK_NEAR(max_diff(resize(picture, 6, 8, interpolation::bicubic), picture), 0.0, 1e-3);

    const image two = gray({{1, 2}, {3, 4}});
    const image up = resize(two, 4, 4, interpolation::nearest);   // every pixel becomes a 2x2 block
    CHECK_EQ(up.at(0, 0), 1.0f);
    CHECK_EQ(up.at(1, 1), 1.0f);
    CHECK_EQ(up.at(0, 2), 2.0f);
    CHECK_EQ(up.at(3, 0), 3.0f);
    CHECK_EQ(up.at(3, 3), 4.0f);

    const image down = resize(ramp(4), 1, 2);   // centres at 0.5 and 2.5 of the ramp 0,10,20,30
    CHECK_NEAR(down.at(0, 0), 5.0, 1e-4);
    CHECK_NEAR(down.at(0, 1), 25.0, 1e-4);

    const image smooth = resize(ramp(8), 1, 16, interpolation::bicubic);   // splines reproduce a line
    CHECK_NEAR(smooth.at(0, 8), 37.5, 1e-3);
    CHECK_NEAR(smooth.at(0, 5), 22.5, 1e-3);

    const image flat = resize(image::full(5, 7, 3, 42.0f), 11, 3);
    CHECK_EQ(flat.height(), std::size_t{11});
    CHECK_EQ(flat.width(), std::size_t{3});
    CHECK_NEAR(flat.at(10, 2, 1), 42.0, 1e-4);
    CHECK_THROWS(resize(picture, 0, 4), std::invalid_argument);

    CHECK_EQ(scale(picture, 2.0).height(), std::size_t{12});
    CHECK_EQ(scale(picture, 2.0).width(), std::size_t{16});
    CHECK_EQ(scale(picture, 0.5, 2.0).height(), std::size_t{12});   // fx = 0.5 (width), fy = 2 (height)
    CHECK_EQ(scale(picture, 0.5, 2.0).width(), std::size_t{4});
    CHECK_THROWS(scale(picture, 0.0), std::invalid_argument);
    CHECK_THROWS(scale(picture, -1.0), std::invalid_argument);
    CHECK_THROWS(scale(picture, 0.01), std::invalid_argument);   // would be 0 pixels

    // ---- translate --------------------------------------------------------------------
    const image row = gray({{1, 2, 3, 4}});
    const image right = translate(row, 1, 0);
    CHECK_EQ(right.at(0, 0), 0.0f);
    CHECK_EQ(right.at(0, 1), 1.0f);
    CHECK_EQ(right.at(0, 3), 3.0f);
    const image half = translate(row, 0.5, 0);
    CHECK_NEAR(half.at(0, 0), 0.5, 1e-5);
    CHECK_NEAR(half.at(0, 1), 1.5, 1e-5);
    const image held = translate(row, 1, 0, interpolation::bilinear, border_mode::replicate);
    CHECK_EQ(held.at(0, 0), 1.0f);
    CHECK_EQ(held.at(0, 1), 1.0f);
    const image filled = translate(row, -1, 0, interpolation::nearest, border_mode::constant, 9.0f);
    CHECK_EQ(filled.at(0, 0), 2.0f);
    CHECK_EQ(filled.at(0, 3), 9.0f);
    const image down1 = translate(gray({{1}, {2}, {3}}), 0, 1);
    CHECK_EQ(down1.at(0, 0), 0.0f);
    CHECK_EQ(down1.at(2, 0), 2.0f);

    // ---- rotate90 / flip / crop -------------------------------------------------------
    const image grid = gray({{1, 2, 3}, {4, 5, 6}});
    const image ccw = rotate90(grid, 1);
    CHECK_EQ(ccw.height(), std::size_t{3});
    CHECK_EQ(ccw.width(), std::size_t{2});
    CHECK_EQ(ccw.at(0, 0), 3.0f);
    CHECK_EQ(ccw.at(0, 1), 6.0f);
    CHECK_EQ(ccw.at(1, 0), 2.0f);
    CHECK_EQ(ccw.at(2, 1), 4.0f);
    const image cw = rotate90(grid, 3);
    CHECK_EQ(cw.at(0, 0), 4.0f);
    CHECK_EQ(cw.at(0, 1), 1.0f);
    CHECK_EQ(cw.at(2, 1), 3.0f);
    CHECK_NEAR(max_diff(rotate90(grid, -1), cw), 0.0, 0.0);
    CHECK_NEAR(max_diff(rotate90(grid, 4), grid), 0.0, 0.0);
    CHECK_NEAR(max_diff(rotate90(rotate90(grid, 1), 1), rotate90(grid, 2)), 0.0, 0.0);
    CHECK_EQ(rotate90(grid, 2).at(0, 0), 6.0f);

    const image mirrored = flip_horizontal(grid);
    CHECK_EQ(mirrored.at(0, 0), 3.0f);
    CHECK_EQ(mirrored.at(1, 2), 4.0f);
    const image upside = flip_vertical(grid);
    CHECK_EQ(upside.at(0, 0), 4.0f);
    CHECK_EQ(upside.at(1, 2), 3.0f);
    CHECK_NEAR(max_diff(flip_horizontal(flip_horizontal(picture)), picture), 0.0, 0.0);

    const image part = crop(picture, 1, 2, 3, 4);
    CHECK_EQ(part.height(), std::size_t{3});
    CHECK_EQ(part.width(), std::size_t{4});
    CHECK_EQ(part.at(0, 0, 1), picture.at(1, 2, 1));
    CHECK_EQ(part.at(2, 3, 2), picture.at(3, 5, 2));
    CHECK_THROWS(crop(picture, 4, 0, 3, 1), std::out_of_range);
    CHECK_THROWS(crop(picture, 0, 5, 1, 4), std::out_of_range);
    CHECK_THROWS(crop(picture, 0, 0, 0, 1), std::out_of_range);

    // ---- rotate -----------------------------------------------------------------------
    const image square = pattern(5, 5);
    CHECK_NEAR(max_diff(rotate(square, 90), rotate90(square, 1)), 0.0, 1e-2);
    CHECK_NEAR(max_diff(rotate(square, -90), rotate90(square, 3)), 0.0, 1e-2);
    CHECK_NEAR(max_diff(rotate(square, 180), rotate90(square, 2)), 0.0, 1e-2);
    CHECK_NEAR(max_diff(rotate(square, 0), square), 0.0, 1e-4);

    const image tall = pattern(3, 5);
    const image turned = rotate(tall, 90, true);
    CHECK_EQ(turned.height(), std::size_t{5});
    CHECK_EQ(turned.width(), std::size_t{3});
    CHECK_NEAR(max_diff(turned, rotate90(tall, 1)), 0.0, 1e-2);
    const image diagonal = rotate(image::full(10, 10, 1, 1.0f), 45, true);
    CHECK_EQ(diagonal.height(), std::size_t{15});
    CHECK_EQ(diagonal.width(), std::size_t{15});
    CHECK_EQ(diagonal.at(7, 7), 1.0f);   // the centre is covered...
    CHECK_EQ(diagonal.at(0, 0), 0.0f);   // ...the corner of the canvas is not
    CHECK_EQ(rotate(image::full(10, 10, 1, 1.0f), 45, false).height(), std::size_t{10});

    // ---- matrices ---------------------------------------------------------------------
    const tensor<double> quarter = rotation_matrix({0.0, 0.0}, 90.0);
    CHECK_NEAR(quarter.at({0, 0}), 0.0, 1e-12);
    CHECK_NEAR(quarter.at({0, 1}), 1.0, 1e-12);
    CHECK_NEAR(quarter.at({1, 0}), -1.0, 1e-12);
    const point turned_point = apply(rotation_matrix({2.0, 2.0}, 90.0), {3.0, 2.0});   // right of the centre
    CHECK_NEAR(turned_point.x, 2.0, 1e-12);
    CHECK_NEAR(turned_point.y, 1.0, 1e-12);   // ends up above it: counter-clockwise on screen
    CHECK_NEAR(apply(rotation_matrix({0.0, 0.0}, 0.0, 2.0), {3.0, 4.0}).x, 6.0, 1e-12);   // scale

    const std::array<point, 3> tri_src = {point{0, 0}, point{1, 0}, point{0, 1}};
    const std::array<point, 3> tri_dst = {point{1, 1}, point{3, 1}, point{1, 4}};
    const tensor<double> affine = affine_transform(tri_src, tri_dst);
    CHECK(affine.shape() == (shape_t{2, 3}));
    CHECK_NEAR(affine.at({0, 0}), 2.0, 1e-9);
    CHECK_NEAR(affine.at({1, 1}), 3.0, 1e-9);
    CHECK_NEAR(affine.at({0, 2}), 1.0, 1e-9);
    CHECK_NEAR(affine.at({1, 2}), 1.0, 1e-9);
    CHECK_THROWS(affine_transform({point{0, 0}, point{1, 1}, point{2, 2}}, tri_dst), std::invalid_argument);

    const std::array<point, 4> quad_src = {point{0, 0}, point{100, 0}, point{100, 80}, point{0, 80}};
    const std::array<point, 4> quad_dst = {point{10, 5}, point{90, 0}, point{100, 80}, point{0, 70}};
    const tensor<double> perspective = perspective_transform(quad_src, quad_dst);
    CHECK(perspective.shape() == (shape_t{3, 3}));
    for (std::size_t i = 0; i < 4; ++i) {
        const point mapped = apply(perspective, quad_src[i]);
        CHECK_NEAR(mapped.x, quad_dst[i].x, 1e-6);
        CHECK_NEAR(mapped.y, quad_dst[i].y, 1e-6);
    }
    CHECK_THROWS(perspective_transform({point{0, 0}, point{1, 0}, point{2, 0}, point{3, 0}}, quad_dst),
                 std::invalid_argument);

    // ---- warps ------------------------------------------------------------------------
    const tensor<double> identity = tensor<double>({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}});
    CHECK_NEAR(max_diff(warp_affine(picture, identity, 6, 8), picture), 0.0, 1e-4);
    const tensor<double> identity3 = tensor<double>({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}});
    CHECK_NEAR(max_diff(warp_perspective(picture, identity3, 6, 8), picture), 0.0, 1e-4);

    const tensor<double> shift3 = tensor<double>({{1.0, 0.0, 1.0}, {0.0, 1.0, 2.0}, {0.0, 0.0, 1.0}});
    CHECK_NEAR(max_diff(warp_perspective(picture, shift3, 6, 8), translate(picture, 1, 2)), 0.0, 1e-4);

    // a perspective that maps a quadrilateral of the picture onto the whole output (a "scan" of a page)
    image page = image::full(20, 20, 1, 0.0f);
    for (std::size_t y = 5; y < 15; ++y)
        for (std::size_t x = 5; x < 15; ++x) page.data()(y, x, 0) = 200.0f;
    const std::array<point, 4> corners = {point{5, 5}, point{14, 5}, point{14, 14}, point{5, 14}};
    const std::array<point, 4> target = {point{0, 0}, point{19, 0}, point{19, 19}, point{0, 19}};
    const image flattened = warp_perspective(page, perspective_transform(corners, target), 20, 20,
                                             interpolation::bilinear, border_mode::replicate);
    CHECK_NEAR(flattened.at(10, 10), 200.0, 1e-3);
    CHECK_NEAR(flattened.at(0, 0), 200.0, 1e-3);
    CHECK_NEAR(flattened.at(19, 19), 200.0, 1e-3);

    CHECK_EQ(warp_affine(picture, identity, 3, 4).height(), std::size_t{3});
    CHECK_THROWS(warp_affine(picture, identity3, 6, 8), std::invalid_argument);       // wrong shape
    CHECK_THROWS(warp_perspective(picture, identity, 6, 8), std::invalid_argument);   // wrong shape
    CHECK_THROWS(warp_affine(picture, tensor<double>::zeros({2, 3}), 6, 8), std::invalid_argument);   // singular
    CHECK_THROWS(warp_affine(picture, identity, 0, 8), std::invalid_argument);

    // a big picture is warped in bands: same answer as one band would give
    const image big = pattern(300, 1100);
    const image big_shift = translate(big, 3, 2, interpolation::nearest);
    CHECK_EQ(big_shift.at(299, 1099, 0), big.at(297, 1096, 0));
    CHECK_EQ(big_shift.at(100, 500, 2), big.at(98, 497, 2));

    return test::exit_code();
}
