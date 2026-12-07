// Walk-through of cognitive_vision: build a picture, convert, resize, rotate, blur,
// detect edges and save the results. No input file is needed.
// Build with -DCOGNITIVE_USE_VISION=ON and run `cognitive_vision_demo [output_dir]`.
#include <iostream>
#include <string>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/io.hpp>
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image/convert.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/geometry/resize.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>

int main(int argc, char** argv) {
    using namespace cognitive::vision;   // image, load / save, to_tensor ...; the operations live in their families

    const std::string out = (argc > 1) ? std::string(argv[1]) + "/" : std::string();

    // A 120 x 160 RGB picture: a white square on a dark blue background.
    image picture = image::full(120, 160, 3, 0.0f);
    for (std::size_t y = 30; y < 90; ++y) {
        for (std::size_t x = 50; x < 110; ++x) {
            picture.data()(y, x, 0) = 255.0f;
            picture.data()(y, x, 1) = 255.0f;
            picture.data()(y, x, 2) = 255.0f;
        }
    }
    std::cout << "picture: " << picture.height() << " x " << picture.width()
              << " x " << picture.channels() << "\n";

    image gray    = color::to_grayscale(picture);                     // free function of a family namespace
    image small   = picture.resize(60, 80);                           // the same, as a member
    image turned  = geometry::rotate(picture, 25, /*expand=*/true);
    image blurred = picture.clone();
    blurred.gaussian_blur_inplace(7);                                 // in place: the pixels of `blurred` change
    image edges   = edge::canny(gray, 50, 150);

    // Features: corners, lines and circles.
    const auto corners = gray.harris_corners();
    const auto lines   = feature::hough_lines(edges, {.threshold = 40, .max_lines = 4});
    std::cout << "corners: " << corners.size() << ", lines: " << lines.size() << "\n";

    // To a tensor: HWC (the default) or CHW with normalisation.
    cognitive::tensor<float> net = to_tensor(picture, {.layout = image_layout::chw, .scale = 1.0 / 255});
    std::cout << "as CHW tensor: " << net.shape()[0] << " x " << net.shape()[1] << " x " << net.shape()[2] << "\n";

    save_image(picture, out + "vision_picture.png");
    save_image(gray,    out + "vision_gray.png");
    save_image(small,   out + "vision_small.png");
    save_image(turned,  out + "vision_rotated.png");
    save_image(blurred, out + "vision_blurred.png");
    save_image(edges,   out + "vision_edges.png");

    std::cout << "rotated: " << turned.height() << " x " << turned.width() << "\n"
              << "saved 6 images in " << (out.empty() ? "the current directory" : out) << "\n";
    return 0;
}
