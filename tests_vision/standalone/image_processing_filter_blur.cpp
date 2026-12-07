// Standalone check: `<cognitive_vision/image_processing/filter/blur.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::filter;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto b = box_blur(img, 3); auto g = gaussian_blur(img, 3); auto m = median_blur(img, 3); auto l = bilateral_filter(img); (void)b; (void)g; (void)m; (void)l;
    return 0;
}
