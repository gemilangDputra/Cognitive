// Standalone check: `<cognitive_vision/video/video_frame.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::video;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto f = video_frame::from_image(img); auto back = f.to_image(); (void)back;
    return 0;
}
