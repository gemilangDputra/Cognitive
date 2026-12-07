// Standalone check: `<cognitive_vision/image_processing/geometry/resize.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/geometry/resize.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::geometry;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto r = resize(img, 2, 2); auto s = scale(img, 0.5); (void)r; (void)s;
    return 0;
}
