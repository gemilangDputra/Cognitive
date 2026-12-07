// Standalone check: `<cognitive_vision/image_processing/segmentation/mask.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/segmentation/mask.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::segmentation;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto m = apply_mask(img, image::full(4, 4, 1, 255.0f)); (void)m;
    return 0;
}
