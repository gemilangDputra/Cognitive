// Standalone check: `<cognitive_vision/image_processing/segmentation/color_range.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/segmentation/color_range.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::segmentation;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto m = in_range(img, {0.0f, 0.0f, 0.0f}, {255.0f, 255.0f, 255.0f}); auto s = segment_hsv(img, hsv_range{}); (void)m; (void)s;
    return 0;
}
