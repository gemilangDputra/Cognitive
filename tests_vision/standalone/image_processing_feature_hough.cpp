// Standalone check: `<cognitive_vision/image_processing/feature/hough.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/feature/hough.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::feature;
    const image img = image::full(8, 8, 1, 0.0f);
    auto l = feature::hough_lines(img, {.threshold = 3}); (void)l;
    auto s = feature::hough_segments(img); (void)s;
    return 0;
}
