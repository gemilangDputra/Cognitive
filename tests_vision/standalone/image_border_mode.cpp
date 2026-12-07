// Standalone check: `<cognitive_vision/image/border_mode.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image/border_mode.hpp>

int main() {
    using namespace cognitive::vision;
    border_mode m = border_mode::reflect; (void)m;
    return 0;
}
