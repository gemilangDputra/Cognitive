#include <cstdint>
#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive_vision/image/convert.hpp>
#include <cognitive_vision/image/image.hpp>

using namespace vt;

int main() {
    const image img = pattern(4, 5);

    // ---- as_tensor: views ------------------------------------------------------------------------
    {
        image copy_of_handle = img.clone();
        tensor<float> hwc = copy_of_handle.as_tensor();
        hwc(0, 0, 0) = 5.0f;                                  // writes reach the image
        CHECK_NEAR(copy_of_handle.at(0, 0, 0), 5.0, 0.0);
        tensor<float> chw = copy_of_handle.as_tensor(image_layout::chw);
        CHECK(chw.shape() == (shape_t{3, 4, 5}));
        CHECK_NEAR(chw.at({1, 2, 3}), copy_of_handle.at(2, 3, 1), 0.0);
        chw(2, 1, 1) = 7.0f;
        CHECK_NEAR(copy_of_handle.at(1, 1, 2), 7.0, 0.0);
        const image& constant = copy_of_handle;
        CHECK(constant.as_tensor().is_read_only());
        CHECK(constant.as_tensor(image_layout::chw).is_read_only());
    }

    // ---- to_tensor: new dense tensors ---------------------------------------------------------------
    {
        tensor<float> chw = to_tensor(img, {.layout = image_layout::chw});
        CHECK(chw.shape() == (shape_t{3, 4, 5}));
        CHECK(properties::is_contiguous(chw));
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t y = 0; y < 4; ++y)
                for (std::size_t x = 0; x < 5; ++x) CHECK_NEAR(chw.at({c, y, x}), img.at(y, x, c), 0.0);
        chw(0, 0, 0) = -1.0f;
        CHECK(img.at(0, 0, 0) != -1.0f);   // a copy

        tensor<float> hwc = to_tensor(img);
        CHECK(hwc.shape() == (shape_t{4, 5, 3}));
        hwc(0, 0, 0) = -1.0f;
        CHECK(img.at(0, 0, 0) != -1.0f);

        const tensor<float> member = img.to_tensor({.layout = image_layout::chw});
        CHECK(member.shape() == (shape_t{3, 4, 5}));

        const tensor<std::uint8_t> bytes = to_tensor<std::uint8_t>(img);
        const auto expected = img.to_u8();
        CHECK_EQ(static_cast<int>(bytes.at({1, 2, 1})), static_cast<int>(expected[(1 * 5 + 2) * 3 + 1]));
        const tensor<double> wide = to_tensor<double>(img, {.layout = image_layout::chw});
        CHECK_NEAR(wide.at({2, 3, 4}), img.at(3, 4, 2), 0.0);
    }

    // ---- normalisation and its inverse ----------------------------------------------------------------
    {
        const image ends = vt::gray({{0.0f, 255.0f}});
        const tensor<float> n = to_tensor(ends, {.scale = 1.0 / 255, .mean = {0.5f}, .std = {0.5f}});
        CHECK_NEAR(n.at({0, 0, 0}), -1.0, 1e-5);
        CHECK_NEAR(n.at({0, 1, 0}), 1.0, 1e-5);
        for (const image_layout layout : {image_layout::hwc, image_layout::chw}) {
            const tensor_options o{.layout = layout, .scale = 1.0 / 255, .mean = {0.485f, 0.456f, 0.406f}, .std = {0.229f, 0.224f, 0.225f}};
            const image back = from_tensor(to_tensor(img, o), o);
            CHECK_NEAR(max_diff(back, img), 0.0, 1e-2);
        }
        const image from_bytes = from_tensor(to_tensor<std::uint8_t>(img, {.layout = image_layout::chw}), {.layout = image_layout::chw});
        CHECK_NEAR(max_diff(from_bytes, img), 0.0, 0.0);   // the pattern holds whole numbers
        CHECK_THROWS(to_tensor(img, {.mean = {1.0f}}), std::invalid_argument);
        CHECK_THROWS(to_tensor(img, {.std = {1.0f, 1.0f, 0.0f}}), std::invalid_argument);
        CHECK_THROWS(to_tensor(img, {.scale = 0.0}), std::invalid_argument);
    }

    // ---- image::from_tensor / assign_tensor ----------------------------------------------------------
    {
        const tensor<float> chw = to_tensor(img, {.layout = image_layout::chw});
        CHECK_NEAR(max_diff(image::from_tensor(chw, image_layout::chw), img), 0.0, 0.0);
        const image flat = from_tensor(tensor<float>::full({3, 4}, 9.0f));
        CHECK_EQ(flat.channels(), std::size_t{1});
        CHECK_THROWS(image::from_tensor(tensor<float>::zeros({2, 2, 2, 2}), image_layout::chw), std::invalid_argument);
        CHECK_THROWS(from_tensor(tensor<float>::zeros({2, 2, 2, 2})), std::invalid_argument);

        image target = image(4, 5, 3);
        image alias = target;
        target.assign_tensor(chw, image_layout::chw);
        CHECK_NEAR(max_diff(alias, img), 0.0, 0.0);   // the shared pixels changed
        CHECK_THROWS(target.assign_tensor(tensor<float>::zeros({3, 3, 3})), std::invalid_argument);
    }

    // ---- batches ----------------------------------------------------------------------------------
    {
        const std::vector<image> two = {img, img.invert()};
        const tensor<float> batch = to_batch<float>(two, {.layout = image_layout::chw});
        CHECK(batch.shape() == (shape_t{2, 3, 4, 5}));
        CHECK_NEAR(batch.at({1, 2, 3, 4}), 255.0f - img.at(3, 4, 2), 0.0);
        const auto back = from_batch<float>(batch, {.layout = image_layout::chw});
        CHECK_EQ(back.size(), std::size_t{2});
        CHECK_NEAR(max_diff(back[0], two[0]), 0.0, 0.0);
        CHECK_NEAR(max_diff(back[1], two[1]), 0.0, 0.0);
        CHECK(to_batch<float>(two).shape() == (shape_t{2, 4, 5, 3}));
        CHECK_THROWS(to_batch<float>(std::vector<image>{}), std::invalid_argument);
        CHECK_THROWS(to_batch<float>(std::vector<image>{img, image(3, 5, 3)}), std::invalid_argument);
        CHECK_THROWS(to_batch<float>(std::vector<image>{img, image(4, 5, 1)}), std::invalid_argument);
        CHECK_THROWS(from_batch<float>(tensor<float>::zeros({3, 4, 5})), std::invalid_argument);
    }
    return test::exit_code();
}
