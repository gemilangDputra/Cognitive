// Standalone check: `<cognitive_vision/image/io.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image/io.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    try { auto x = load_image("missing.png"); (void)x; } catch (...) {}
    return 0;
}
