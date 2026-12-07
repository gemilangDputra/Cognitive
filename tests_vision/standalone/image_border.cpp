// Standalone check: `<cognitive_vision/image/border.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto p = pad(img, 1); (void)p;
    return 0;
}
