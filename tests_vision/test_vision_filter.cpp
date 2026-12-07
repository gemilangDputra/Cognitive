#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/filter/kernel.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>

using namespace vt;
using namespace cognitive::vision::filter;

int main() {
    // ---- gaussian_kernel --------------------------------------------------------------
    const tensor<float> k = gaussian_kernel(5, 1.0);
    CHECK(k.shape() == (shape_t{5}));
    CHECK_NEAR(k.sum().item(), 1.0, 1e-6);
    CHECK_NEAR(k.at({0}), k.at({4}), 1e-7);
    CHECK_NEAR(k.at({1}), k.at({3}), 1e-7);
    CHECK_NEAR(k.at({2}), 0.40262, 1e-4);
    CHECK(k.at({2}) > k.at({1}) && k.at({1}) > k.at({0}));
    CHECK_NEAR(gaussian_kernel(7).sum().item(), 1.0, 1e-6);   // sigma derived from the size
    CHECK_NEAR(gaussian_kernel(1).at({0}), 1.0, 1e-7);
    CHECK_THROWS(gaussian_kernel(4), std::invalid_argument);
    CHECK_THROWS(gaussian_kernel(0), std::invalid_argument);

    // ---- gaussian_blur ----------------------------------------------------------------
    const image flat = image::full(8, 9, 3, 77.0f);
    CHECK_NEAR(max_diff(gaussian_blur(flat, 5, 1.5), flat), 0.0, 1e-3);

    image dot = image::full(9, 9, 1, 0.0f);
    dot.data()(4, 4, 0) = 255.0f;
    const image blurred = gaussian_blur(dot, 3, 1.0);
    CHECK_NEAR(blurred.at(4, 4), 255.0 * 0.45187 * 0.45187, 0.05);
    CHECK_NEAR(blurred.at(4, 5), 255.0 * 0.45187 * 0.27406, 0.05);
    CHECK_NEAR(blurred.at(5, 5), 255.0 * 0.27406 * 0.27406, 0.05);
    CHECK_NEAR(blurred.data().sum().item(), 255.0, 0.05);   // brightness is conserved
    CHECK_EQ(blurred.at(0, 0), 0.0f);

    CHECK_NEAR(max_diff(gaussian_blur(dot, 0, 1.0), gaussian_blur(dot, 7, 1.0)), 0.0, 1e-6);   // ksize from sigma
    CHECK_THROWS(gaussian_blur(dot, 0, 0.0), std::invalid_argument);
    CHECK_THROWS(gaussian_blur(dot, 4, 1.0), std::invalid_argument);

    // channels are filtered independently
    const image picture = pattern(7, 8);
    const image blurred_rgb = gaussian_blur(picture, 5, 1.0);
    for (std::size_t c = 0; c < 3; ++c) {
        const image one = image::from_tensor(picture.data().select(2, static_cast<std::ptrdiff_t>(c)).copy());
        const image one_blurred = gaussian_blur(one, 5, 1.0);
        CHECK_NEAR(blurred_rgb.at(3, 4, c), one_blurred.at(3, 4), 1e-3);
        CHECK_NEAR(blurred_rgb.at(0, 7, c), one_blurred.at(0, 7), 1e-3);
    }

    // ---- box_blur and filter_2d -------------------------------------------------------
    image spike = image::full(5, 5, 1, 0.0f);
    spike.data()(2, 2, 0) = 9.0f;
    const image boxed = box_blur(spike, 3);
    CHECK_NEAR(boxed.at(2, 2), 1.0, 1e-5);
    CHECK_NEAR(boxed.at(1, 3), 1.0, 1e-5);
    CHECK_NEAR(boxed.at(0, 0), 0.0, 1e-5);
    CHECK_THROWS(box_blur(spike, 2), std::invalid_argument);

    const tensor<float> identity({{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 0.f}});
    CHECK_NEAR(max_diff(filter_2d(picture, identity), picture), 0.0, 1e-4);
    const tensor<float> shift_left({{0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, {0.f, 0.f, 0.f}});   // out(x) = in(x + 1)
    const image moved = filter_2d(vt::gray({{1, 2, 3, 4}}), shift_left, border_mode::replicate);
    CHECK_EQ(moved.at(0, 0), 2.0f);
    CHECK_EQ(moved.at(0, 3), 4.0f);
    const tensor<float> uneven({{1.f, 1.f}, {1.f, 1.f}});
    CHECK_THROWS(filter_2d(picture, uneven), std::invalid_argument);
    CHECK_THROWS(filter_2d(picture, tensor<float>({1.f, 1.f, 1.f})), std::invalid_argument);   // not 2-d
    CHECK_THROWS(filter_separable(picture, uneven, k), std::invalid_argument);                 // not 1-d

    // separable == full 2-d kernel built as the outer product
    const tensor<float> outer = k.unsqueeze(1).matmul(k.unsqueeze(0));   // (5,1) @ (1,5)
    CHECK_NEAR(max_diff(filter_2d(picture, outer), filter_separable(picture, k, k)), 0.0, 1e-3);

    // ---- median_blur ------------------------------------------------------------------
    image noisy = image::full(7, 7, 1, 10.0f);
    noisy.data()(3, 3, 0) = 255.0f;   // salt
    noisy.data()(1, 5, 0) = 0.0f;     // pepper
    const image cleaned = median_blur(noisy, 3);
    CHECK_NEAR(max_diff(cleaned, image::full(7, 7, 1, 10.0f)), 0.0, 0.0);
    CHECK_NEAR(gaussian_blur(noisy, 3, 1.0).at(3, 3), 10.0, 1e9);   // (the Gaussian only smears it: see below)
    CHECK(gaussian_blur(noisy, 3, 1.0).at(3, 3) > 50.0f);

    image step = image::full(6, 8, 1, 0.0f);
    for (std::size_t y = 0; y < 6; ++y)
        for (std::size_t x = 4; x < 8; ++x) step.data()(y, x, 0) = 100.0f;
    CHECK_NEAR(max_diff(median_blur(step, 3), step), 0.0, 0.0);   // edges survive
    CHECK_NEAR(max_diff(median_blur(step, 5), step), 0.0, 0.0);
    CHECK_NEAR(max_diff(median_blur(picture, 1), picture), 0.0, 0.0);
    CHECK_EQ(median_blur(picture, 3).channels(), std::size_t{3});
    CHECK_THROWS(median_blur(picture, 4), std::invalid_argument);

    // ---- bilateral_filter -------------------------------------------------------------
    CHECK_NEAR(max_diff(bilateral_filter(flat, 5, 30, 3), flat), 0.0, 1e-3);

    image edge = image::full(9, 12, 1, 0.0f);
    for (std::size_t y = 0; y < 9; ++y)
        for (std::size_t x = 6; x < 12; ++x) edge.data()(y, x, 0) = 200.0f;
    const image keeps = bilateral_filter(edge, 5, 20, 3);
    const image smears = gaussian_blur(edge, 5, 1.5);
    CHECK_NEAR(keeps.at(4, 5), 0.0, 1e-2);       // the edge stays sharp...
    CHECK_NEAR(keeps.at(4, 6), 200.0, 1e-2);
    CHECK(smears.at(4, 5) > 20.0f);              // ...a Gaussian smears it

    // it smooths small differences
    image grain = image::full(9, 9, 1, 100.0f);
    grain.data()(4, 4, 0) = 110.0f;
    const image calmed = bilateral_filter(grain, 5, 50, 5);
    CHECK(calmed.at(4, 4) < 110.0f && calmed.at(4, 4) > 100.0f);

    const image color_edge = bilateral_filter(picture, 0, 40, 2.0);   // diameter from sigma_space
    CHECK_EQ(color_edge.channels(), std::size_t{3});
    CHECK_THROWS(bilateral_filter(picture, 5, 0.0, 3.0), std::invalid_argument);
    CHECK_THROWS(bilateral_filter(picture, 5, 30.0, -1.0), std::invalid_argument);

    return test::exit_code();
}
