// Standalone check: `<cognitive_vision/video/video_options.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/video_options.hpp>

int main() {
    using namespace cognitive::vision::video;
    video_options options{.codec = "mpeg4", .fps = 24.0, .crf = 20};
    options.codec_options["x"] = "y";
    return to_string(options).empty() ? 1 : 0;
}
