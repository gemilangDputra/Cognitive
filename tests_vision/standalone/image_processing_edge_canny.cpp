// Standalone check: `<cognitive_vision/image_processing/edge/canny.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::edge;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto e = canny(img, 50.0, 150.0); (void)e;
    return 0;
}
