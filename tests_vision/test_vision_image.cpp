#include <filesystem>
#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image/io.hpp>
#include <cognitive_vision/image_processing/color/color_space.hpp>

using namespace vt;
using namespace cognitive::vision::color;

int main() {
    // ---- construction -----------------------------------------------------------------
    image zero(2, 3, 3);
    CHECK_EQ(zero.height(), std::size_t{2});
    CHECK_EQ(zero.width(), std::size_t{3});
    CHECK_EQ(zero.channels(), std::size_t{3});
    CHECK_EQ(zero.size(), std::size_t{18});
    CHECK_EQ(zero.at(1, 2, 2), 0.0f);
    CHECK_THROWS(image(0, 1, 1), std::invalid_argument);
    CHECK_THROWS(image(1, 0, 1), std::invalid_argument);
    CHECK_THROWS(image(1, 1, 0), std::invalid_argument);
    CHECK_EQ(image::full(2, 2, 1, 7.5f).at(1, 1), 7.5f);
    CHECK_THROWS(zero.at(2, 0, 0), std::exception);

    // ---- 8-bit samples ----------------------------------------------------------------
    const std::vector<std::uint8_t> bytes = {10, 20, 30, 40};
    const image from_bytes = image::from_u8(bytes, 2, 2, 1);
    CHECK_EQ(from_bytes.at(1, 1), 40.0f);
    CHECK(from_bytes.to_u8() == bytes);
    CHECK_THROWS(image::from_u8(bytes, 3, 2, 1), std::invalid_argument);

    image odd(1, 5, 1);
    const float values[5] = {300.0f, -5.0f, 1.4f, 1.6f, std::nanf("")};
    for (std::size_t i = 0; i < 5; ++i) odd.data()(0, i, 0) = values[i];
    const std::vector<std::uint8_t> expected = {255, 0, 1, 2, 0};   // clamped, rounded, NaN -> 0
    CHECK(odd.to_u8() == expected);

    // ---- from_tensor ------------------------------------------------------------------
    const image flat = image::from_tensor(tensor<float>::arange(0.0f, 6.0f).reshape({2, 3}));
    CHECK_EQ(flat.channels(), std::size_t{1});
    CHECK_EQ(flat.at(1, 0), 3.0f);

    // a transposed view is not row-major: the image takes a dense copy with the right values
    const tensor<float> transposed = tensor<float>::arange(0.0f, 6.0f).reshape({2, 3}).transpose(0, 1);
    const image from_view = image::from_tensor(transposed);
    CHECK_EQ(from_view.height(), std::size_t{3});
    CHECK_EQ(from_view.width(), std::size_t{2});
    CHECK_EQ(from_view.at(0, 1), 3.0f);
    CHECK_EQ(from_view.at(2, 0), 2.0f);
    CHECK_THROWS(image::from_tensor(tensor<float>::zeros({4})), std::invalid_argument);
    CHECK_THROWS(image::from_tensor(tensor<float>::zeros({2, 2, 2, 2})), std::invalid_argument);

    // ---- handle semantics and tensor access -------------------------------------------
    image a = image::full(2, 2, 1, 1.0f);
    image shared = a;
    image copy = a.clone();
    a.data().fill(9.0f);
    CHECK_EQ(shared.at(0, 0), 9.0f);   // a copy of the handle shares the pixels
    CHECK_EQ(copy.at(0, 0), 1.0f);     // clone() does not
    CHECK_NEAR(a.data().sum().item(), 36.0, 1e-6);   // tensor mathematics on the pixels
    image rgb(2, 2, 3);
    rgb.plane(1).fill(4.0f);
    CHECK_EQ(rgb.at(1, 1, 1), 4.0f);
    CHECK_EQ(rgb.at(1, 1, 0), 0.0f);
    CHECK(same_size(rgb, a));
    CHECK(!same_size(rgb, image(3, 2, 3)));

    // ---- pad --------------------------------------------------------------------------
    const image small = gray({{1, 2}, {3, 4}});
    const image constant = pad(small, 1, border_mode::constant, 9.0f);
    CHECK_EQ(constant.height(), std::size_t{4});
    CHECK_EQ(constant.at(0, 0), 9.0f);
    CHECK_EQ(constant.at(1, 1), 1.0f);
    CHECK_EQ(constant.at(2, 2), 4.0f);
    const image replicate = pad(small, 1, border_mode::replicate);
    CHECK_EQ(replicate.at(0, 0), 1.0f);
    CHECK_EQ(replicate.at(3, 3), 4.0f);
    CHECK_EQ(replicate.at(0, 3), 2.0f);
    const image reflect = pad(small, 1, border_mode::reflect);
    CHECK_EQ(reflect.at(0, 0), 4.0f);   // mirrored without repeating the edge
    CHECK_EQ(reflect.at(0, 1), 3.0f);
    const image uneven = pad(small, 0, 2, 1, 0, border_mode::constant);
    CHECK_EQ(uneven.height(), std::size_t{4});
    CHECK_EQ(uneven.width(), std::size_t{3});
    CHECK_EQ(uneven.at(0, 1), 1.0f);
    // padding much wider than the image still works (reflection repeats)
    const image wide = pad(small, 5, border_mode::reflect);
    CHECK_EQ(wide.height(), std::size_t{12});

    // ---- files ------------------------------------------------------------------------
    const auto dir = std::filesystem::temp_directory_path() / "cognitive_vision_test_image";
    std::filesystem::create_directories(dir);
    const image picture = pattern(7, 9);

    const std::string png = (dir / "picture.png").string();
    save_image(picture, png);
    const image back = load_image(png);
    CHECK_EQ(back.channels(), std::size_t{3});
    CHECK_NEAR(max_diff(picture, back), 0.0, 1e-6);   // PNG is lossless

    const image as_gray = load_image(png, 1);
    CHECK_EQ(as_gray.channels(), std::size_t{1});
    const image as_rgba = load_image(png, 4);
    CHECK_EQ(as_rgba.channels(), std::size_t{4});
    CHECK_EQ(as_rgba.at(0, 0, 3), 255.0f);

    const std::string jpg = (dir / "picture.JPG").string();   // extension is case-insensitive
    save_image(picture, jpg, 95);
    const image lossy = load_image(jpg);
    CHECK_EQ(lossy.height(), std::size_t{7});
    CHECK_EQ(lossy.width(), std::size_t{9});

    save_image(to_grayscale(picture), (dir / "gray.bmp").string());
    CHECK_EQ(load_image((dir / "gray.bmp").string(), 1).channels(), std::size_t{1});

    CHECK_THROWS(save_image(picture, (dir / "picture.xyz").string()), std::invalid_argument);
    CHECK_THROWS(save_image(image(2, 2, 2), png), std::invalid_argument);
    CHECK_THROWS(load_image((dir / "missing.png").string()), std::runtime_error);
    CHECK_THROWS(load_image(png, 2), std::invalid_argument);
    std::filesystem::remove_all(dir);

    return test::exit_code();
}
