// Standalone check: `<cognitive_vision/image_processing/geometry/warp.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/geometry/warp.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::geometry;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    cognitive::tensor<double> m({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}); auto w = warp_affine(img, m, 4, 4); (void)w;
    return 0;
}
