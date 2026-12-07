// Standalone check: `<cognitive_vision/video/pixel_format.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/pixel_format.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::video;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto c = channels_of(pixel_format::rgb24); auto n = to_string(pixel_format::gray8); (void)c; (void)n;
    return 0;
}
