// Standalone check: `<cognitive_vision/image_processing/geometry/rotate.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::geometry;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto r = rotate(img, 30.0); auto q = rotate90(img); (void)r; (void)q;
    return 0;
}
