// Standalone check: `<cognitive_vision/image_processing/feature/harris.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::feature;
    const image img = image::full(8, 8, 1, 10.0f);
    auto r = feature::harris_response(img); (void)r;
    auto c = feature::shi_tomasi_corners(img); (void)c;
    return 0;
}
