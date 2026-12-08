// Standalone check: `<cognitive_vision/video/video_writer.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/video_writer.hpp>

int main() {
    using namespace cognitive::vision::video;
    try {
        video_writer writer("/nonexistent/dir/out.mp4", {.codec = "mpeg4"});
        writer.write(cognitive::vision::image::full(4, 4, 3, 10.0f));
        writer.close();
    } catch (...) {}
    return 0;
}
