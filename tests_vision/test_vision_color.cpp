#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/color/intensity.hpp>

using namespace vt;
using namespace cognitive::vision::color;

namespace {
    image one_pixel(float r, float g, float b) {
        image img(1, 1, 3);
        img.data()(0, 0, 0) = r;
        img.data()(0, 0, 1) = g;
        img.data()(0, 0, 2) = b;
        return img;
    }
}

int main() {
    // ---- grayscale --------------------------------------------------------------------
    CHECK_NEAR(to_grayscale(one_pixel(255, 0, 0)).at(0, 0), 0.299 * 255, 1e-3);
    CHECK_NEAR(to_grayscale(one_pixel(0, 255, 0)).at(0, 0), 0.587 * 255, 1e-3);
    CHECK_NEAR(to_grayscale(one_pixel(0, 0, 255)).at(0, 0), 0.114 * 255, 1e-3);
    CHECK_NEAR(to_grayscale(one_pixel(255, 255, 255)).at(0, 0), 255.0, 1e-2);

    const image picture = pattern(5, 6);
    const image gray = to_grayscale(picture);
    CHECK_EQ(gray.channels(), std::size_t{1});
    CHECK_EQ(gray.height(), std::size_t{5});
    CHECK_NEAR(gray.at(3, 4), 0.299 * picture.at(3, 4, 0) + 0.587 * picture.at(3, 4, 1) + 0.114 * picture.at(3, 4, 2), 1e-3);

    image rgba(1, 2, 4);
    rgba.data()(0, 1, 0) = 100.0f;
    rgba.data()(0, 1, 3) = 255.0f;   // alpha does not count
    CHECK_NEAR(to_grayscale(rgba).at(0, 1), 29.9, 1e-3);

    const image already = to_grayscale(gray);
    CHECK_NEAR(max_diff(already, gray), 0.0, 0.0);
    CHECK_THROWS(to_grayscale(image(2, 2, 2)), std::invalid_argument);

    const image rgb_again = gray_to_rgb(gray);
    CHECK_EQ(rgb_again.channels(), std::size_t{3});
    CHECK_EQ(rgb_again.at(2, 3, 0), gray.at(2, 3));
    CHECK_EQ(rgb_again.at(2, 3, 2), gray.at(2, 3));
    CHECK_THROWS(gray_to_rgb(picture), std::invalid_argument);

    // ---- HSV --------------------------------------------------------------------------
    const image red = rgb_to_hsv(one_pixel(255, 0, 0));
    CHECK_NEAR(red.at(0, 0, 0), 0.0, 1e-4);
    CHECK_NEAR(red.at(0, 0, 1), 1.0, 1e-5);
    CHECK_NEAR(red.at(0, 0, 2), 1.0, 1e-5);
    CHECK_NEAR(rgb_to_hsv(one_pixel(0, 255, 0)).at(0, 0, 0), 120.0, 1e-3);
    CHECK_NEAR(rgb_to_hsv(one_pixel(0, 0, 255)).at(0, 0, 0), 240.0, 1e-3);
    CHECK_NEAR(rgb_to_hsv(one_pixel(255, 255, 0)).at(0, 0, 0), 60.0, 1e-3);
    const image grey = rgb_to_hsv(one_pixel(51, 51, 51));
    CHECK_NEAR(grey.at(0, 0, 1), 0.0, 1e-6);
    CHECK_NEAR(grey.at(0, 0, 2), 0.2, 1e-5);
    CHECK_NEAR(rgb_to_hsv(one_pixel(255, 0, 30)).at(0, 0, 0), 360.0 - 60.0 * 30.0 / 255.0, 1e-3);

    CHECK_NEAR(max_diff(hsv_to_rgb(rgb_to_hsv(picture)), picture), 0.0, 1e-2);   // round trip
    CHECK_THROWS(rgb_to_hsv(gray), std::invalid_argument);
    CHECK_THROWS(hsv_to_rgb(gray), std::invalid_argument);

    // ---- intensity --------------------------------------------------------------------
    const image row = vt::gray({{0, 100, 200, 255}});
    const image inverted = invert(row);
    CHECK_EQ(inverted.at(0, 0), 255.0f);
    CHECK_EQ(inverted.at(0, 2), 55.0f);

    const image adjusted = adjust_brightness_contrast(row, 2.0f, 10.0f);
    CHECK_EQ(adjusted.at(0, 0), 10.0f);
    CHECK_EQ(adjusted.at(0, 1), 210.0f);
    CHECK_EQ(adjusted.at(0, 2), 255.0f);   // clamped
    CHECK_EQ(adjust_brightness_contrast(row, 1.0f, -150.0f).at(0, 1), 0.0f);

    const image clamped = clamp_pixels(row, 50.0f, 150.0f);
    CHECK_EQ(clamped.at(0, 0), 50.0f);
    CHECK_EQ(clamped.at(0, 1), 100.0f);
    CHECK_EQ(clamped.at(0, 3), 150.0f);
    CHECK_THROWS(clamp_pixels(row, 5.0f, 1.0f), std::invalid_argument);

    return test::exit_code();
}
