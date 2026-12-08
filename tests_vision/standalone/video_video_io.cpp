// Standalone check: `<cognitive_vision/video/io.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/io.hpp>

int main() {
    using namespace cognitive::vision::video;
    try { (void)load_video("missing.mp4", {.first = 1}); } catch (...) {}
    try { save_video(std::span<const video_frame>{}, "out.mp4"); } catch (...) {}
    return 0;
}
