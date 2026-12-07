// Standalone check: `<cognitive_vision/flat.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/flat.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    const image img = image::full(8, 8, 3, 100.0f);
    auto a = resize(img, 4, 4); auto b = canny(a, 50, 150); (void)b;
    return 0;
}
