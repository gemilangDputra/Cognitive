#include <set>
#include <stdexcept>
#include <tuple>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>
#include <cognitive_vision/image_processing/segmentation/color_range.hpp>
#include <cognitive_vision/image_processing/segmentation/mask.hpp>
#include <cognitive_vision/image_processing/segmentation/kmeans.hpp>

using namespace vt;
using namespace cognitive::vision::segmentation;

namespace {
    image rgb_row(std::initializer_list<std::array<float, 3>> pixels) {
        image img(1, pixels.size(), 3);
        std::size_t x = 0;
        for (const auto& p : pixels) {
            for (std::size_t c = 0; c < 3; ++c) img.data()(0, x, c) = p[c];
            ++x;
        }
        return img;
    }
}

int main() {
    // ---- threshold --------------------------------------------------------------------
    const image row = gray({{10, 100, 150, 200}});
    const auto values = [](const image& img) {
        std::vector<float> v;
        for (std::size_t x = 0; x < img.width(); ++x) v.push_back(img.at(0, x));
        return v;
    };
    CHECK(values(threshold(row, 100)) == (std::vector<float>{0, 0, 255, 255}));   // strictly greater
    CHECK(values(threshold(row, 100, 1.0, threshold_type::binary)) == (std::vector<float>{0, 0, 1, 1}));
    CHECK(values(threshold(row, 100, 255, threshold_type::binary_inv)) == (std::vector<float>{255, 255, 0, 0}));
    CHECK(values(threshold(row, 100, 255, threshold_type::trunc)) == (std::vector<float>{10, 100, 100, 100}));
    CHECK(values(threshold(row, 100, 255, threshold_type::to_zero)) == (std::vector<float>{0, 0, 150, 200}));
    CHECK(values(threshold(row, 100, 255, threshold_type::to_zero_inv)) == (std::vector<float>{10, 100, 0, 0}));
    CHECK_EQ(threshold(pattern(3, 3), 128).channels(), std::size_t{3});

    // ---- otsu -------------------------------------------------------------------------
    image two_tone(6, 8, 1);
    for (std::size_t y = 0; y < 6; ++y)
        for (std::size_t x = 0; x < 8; ++x) two_tone.data()(y, x, 0) = x < 4 ? 50.0f : 200.0f;
    const double t = otsu_threshold(two_tone);
    CHECK(t >= 50.0 && t < 200.0);
    CHECK_EQ(count_value(threshold(two_tone, t), 255.0f), std::size_t{24});   // splits exactly in half
    CHECK_NEAR(otsu_threshold(image::full(4, 4, 1, 90.0f)), 0.0, 0.0);        // nothing to separate
    CHECK_THROWS(otsu_threshold(pattern(3, 3)), std::invalid_argument);

    // ---- in_range ---------------------------------------------------------------------
    const image two_pixels = rgb_row({{10, 20, 30}, {100, 200, 50}});
    const image mask = in_range(two_pixels, {0, 0, 0}, {50, 50, 50});
    CHECK_EQ(mask.channels(), std::size_t{1});
    CHECK_EQ(mask.at(0, 0), 255.0f);
    CHECK_EQ(mask.at(0, 1), 0.0f);
    CHECK_EQ(in_range(two_pixels, {10, 20, 30}, {10, 20, 30}).at(0, 0), 255.0f);   // bounds are inclusive
    CHECK_EQ(in_range(two_pixels, {0, 0, 0}, {255, 255, 49}).at(0, 1), 0.0f);      // one channel out is enough
    CHECK_THROWS(in_range(two_pixels, {0, 0}, {1, 1}), std::invalid_argument);
    CHECK_THROWS(in_range(two_pixels, {5, 0, 0}, {1, 1, 1}), std::invalid_argument);

    // ---- HSV segmentation -------------------------------------------------------------
    const image colors = rgb_row({{255, 0, 0}, {255, 0, 30}, {0, 255, 0}, {0, 0, 255}, {200, 190, 190}});
    hsv_range reds;
    reds.hue_min = 340.0f;   // wraps around 360
    reds.hue_max = 20.0f;
    reds.saturation_min = 0.5f;
    const image red_mask = segment_hsv(colors, reds);
    CHECK_EQ(red_mask.at(0, 0), 255.0f);   // hue 0
    CHECK_EQ(red_mask.at(0, 1), 255.0f);   // hue 353
    CHECK_EQ(red_mask.at(0, 2), 0.0f);     // green
    CHECK_EQ(red_mask.at(0, 3), 0.0f);     // blue
    CHECK_EQ(red_mask.at(0, 4), 0.0f);     // pale: too little saturation
    hsv_range greens;
    greens.hue_min = 90.0f;
    greens.hue_max = 150.0f;
    const image green_mask = segment_hsv(colors, greens);
    CHECK_EQ(green_mask.at(0, 2), 255.0f);
    CHECK_EQ(green_mask.at(0, 0), 0.0f);
    CHECK_THROWS(segment_hsv(gray({{1.0f}}), greens), std::invalid_argument);

    // ---- apply_mask -------------------------------------------------------------------
    const image kept = apply_mask(rgb_row({{10, 20, 30}, {40, 50, 60}}), gray({{255.0f, 0.0f}}));
    CHECK_EQ(kept.at(0, 0, 2), 30.0f);
    CHECK_EQ(kept.at(0, 1, 0), 0.0f);
    CHECK_EQ(kept.at(0, 1, 2), 0.0f);
    CHECK_THROWS(apply_mask(two_pixels, gray({{1.0f}})), std::invalid_argument);
    CHECK_THROWS(apply_mask(two_pixels, image(1, 2, 2)), std::invalid_argument);
    // the whole chain: select the red pixels of a picture
    const image only_red = apply_mask(colors, red_mask);
    CHECK_EQ(only_red.at(0, 0, 0), 255.0f);
    CHECK_EQ(only_red.at(0, 2, 1), 0.0f);

    // ---- k-means ----------------------------------------------------------------------
    image blobs(8, 8, 3);
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x) {
            const bool left = x < 4;
            const float jitter = static_cast<float>((x * 3 + y * 5) % 7);   // 0..6
            blobs.data()(y, x, 0) = (left ? 200.0f : 10.0f) + jitter;
            blobs.data()(y, x, 1) = 10.0f + jitter;
            blobs.data()(y, x, 2) = (left ? 10.0f : 200.0f) + jitter;
        }
    const kmeans_result result = kmeans_segment(blobs, 2, 20, 1);
    CHECK(result.labels.shape() == (shape_t{8, 8}));
    CHECK(result.centers.shape() == (shape_t{2, 3}));
    CHECK_EQ(result.segmented.channels(), std::size_t{3});
    const std::int64_t left_label = result.labels.at({0, 0}), right_label = result.labels.at({0, 7});
    CHECK(left_label != right_label);
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x) CHECK_EQ(result.labels.at({y, x}), x < 4 ? left_label : right_label);
    std::set<std::tuple<float, float, float>> distinct;
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x)
            distinct.insert({result.segmented.at(y, x, 0), result.segmented.at(y, x, 1), result.segmented.at(y, x, 2)});
    CHECK_EQ(distinct.size(), std::size_t{2});
    CHECK_NEAR(result.centers.at({static_cast<std::size_t>(left_label), 0}), 203.0, 1.5);   // mean of 200 + jitter
    CHECK_NEAR(result.centers.at({static_cast<std::size_t>(right_label), 2}), 203.0, 1.5);

    const kmeans_result again = kmeans_segment(blobs, 2, 20, 1);   // same seed, same answer
    CHECK_NEAR(max_diff(again.segmented, result.segmented), 0.0, 0.0);

    const kmeans_result extra = kmeans_segment(blobs, 3, 20, 7);   // more clusters than colours: still valid
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x) {
            const std::int64_t id = extra.labels.at({y, x});
            CHECK(id >= 0 && id < 3);
        }
    CHECK(kmeans_segment(image::full(3, 3, 1, 5.0f), 2).centers.shape() == (shape_t{2, 1}));   // identical pixels
    CHECK(kmeans_segment(image(1, 2, 3), 5).centers.shape() == (shape_t{2, 3}));               // more clusters than pixels
    CHECK_THROWS(kmeans_segment(blobs, 0), std::invalid_argument);
    CHECK_THROWS(kmeans_segment(blobs, 2, 0), std::invalid_argument);

    return test::exit_code();
}
