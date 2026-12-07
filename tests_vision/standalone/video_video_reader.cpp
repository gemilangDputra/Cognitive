// Standalone check: `<cognitive_vision/video/video_reader.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/video_reader.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::video;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    try { video_reader r("missing.mp4"); } catch (...) {}
    return 0;
}
