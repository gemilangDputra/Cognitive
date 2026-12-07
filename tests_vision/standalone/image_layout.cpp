// Standalone check: `<cognitive_vision/image/layout.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image/layout.hpp>

int main() {
    using namespace cognitive::vision;
    tensor_options o{.layout = image_layout::chw, .scale = 1.0 / 255}; (void)o;
    return 0;
}
