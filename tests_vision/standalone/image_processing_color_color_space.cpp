// Standalone check: `<cognitive_vision/image_processing/color/color_space.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::color;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto g = to_grayscale(img); auto h = rgb_to_hsv(img); (void)g; (void)h;
    return 0;
}
