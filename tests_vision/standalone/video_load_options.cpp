// Standalone check: `<cognitive_vision/video/load_options.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/video/load_options.hpp>

int main() {
    cognitive::vision::video::load_options options{.first = 2, .count = 5, .step = 2};
    return options.step == 2 ? 0 : 1;
}
