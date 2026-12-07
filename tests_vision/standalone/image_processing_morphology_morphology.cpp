// Standalone check: `<cognitive_vision/image_processing/morphology/morphology.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/morphology/morphology.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::morphology;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto e = erode(img); auto d = dilate(img); auto o = morphology_open(img); auto c = morphology_close(img); (void)e; (void)d; (void)o; (void)c;
    return 0;
}
