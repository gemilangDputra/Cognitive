#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/morphology/morphology.hpp>

using namespace vt;
using namespace cognitive::vision::morphology;

namespace {
    image block(std::size_t size, std::size_t y0, std::size_t x0, std::size_t extent) {
        image img(size, size, 1);
        for (std::size_t y = y0; y < y0 + extent; ++y)
            for (std::size_t x = x0; x < x0 + extent; ++x) img.data()(y, x, 0) = 255.0f;
        return img;
    }
}

int main() {
    // a single pixel disappears when eroded and becomes a 3x3 block when dilated
    const image speck = block(7, 3, 3, 1);
    CHECK_EQ(count_value(erode(speck), 255.0f), std::size_t{0});
    const image grown = dilate(speck);
    CHECK_EQ(count_value(grown, 255.0f), std::size_t{9});
    CHECK_EQ(grown.at(2, 2), 255.0f);
    CHECK_EQ(grown.at(4, 4), 255.0f);
    CHECK_EQ(grown.at(1, 3), 0.0f);
    CHECK_EQ(count_value(dilate(speck, 3, 2), 255.0f), std::size_t{25});   // two iterations: 5x5
    CHECK_EQ(count_value(dilate(speck, 5), 255.0f), std::size_t{25});      // a 5x5 window does the same at once

    const image big = block(9, 2, 2, 5);
    CHECK_EQ(count_value(erode(big), 255.0f), std::size_t{9});
    CHECK_EQ(count_value(erode(big, 3, 2), 255.0f), std::size_t{1});
    CHECK_EQ(count_value(erode(big, 1), 255.0f), std::size_t{25});   // 1x1 window: no change

    // the edge of the picture does not erode
    CHECK_EQ(count_value(erode(image::full(5, 5, 1, 255.0f)), 255.0f), std::size_t{25});
    CHECK_EQ(count_value(dilate(image::full(5, 5, 1, 0.0f)), 255.0f), std::size_t{0});

    // opening removes specks and keeps blocks
    image noisy = big.clone();
    noisy.data()(0, 0, 0) = 255.0f;
    noisy.data()(8, 5, 0) = 255.0f;
    const image opened = morphology_open(noisy);
    CHECK_EQ(count_value(opened, 255.0f), std::size_t{25});
    CHECK_NEAR(max_diff(opened, big), 0.0, 0.0);

    // closing fills holes and keeps blocks
    image holed = big.clone();
    holed.data()(4, 4, 0) = 0.0f;
    holed.data()(3, 5, 0) = 0.0f;
    const image closed = morphology_close(holed);
    CHECK_NEAR(max_diff(closed, big), 0.0, 0.0);

    // works on colour images, channel by channel
    const image picture = pattern(6, 6);
    const image maxed = dilate(picture);
    CHECK_EQ(maxed.channels(), std::size_t{3});
    for (std::size_t c = 0; c < 3; ++c) CHECK(maxed.at(2, 2, c) >= picture.at(2, 2, c));
    const image mined = erode(picture);
    for (std::size_t c = 0; c < 3; ++c) CHECK(mined.at(2, 2, c) <= picture.at(2, 2, c));

    CHECK_THROWS(erode(big, 2), std::invalid_argument);
    CHECK_THROWS(dilate(big, 0), std::invalid_argument);
    CHECK_THROWS(morphology_open(big, 4), std::invalid_argument);

    return test::exit_code();
}
