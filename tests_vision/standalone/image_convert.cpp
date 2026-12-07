// Standalone check: `<cognitive_vision/image/convert.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image/convert.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    const image img = image::full(4, 5, 3, 1.0f);
    auto t = to_tensor(img, {.layout = image_layout::chw});
    auto back = from_tensor(t, {.layout = image_layout::chw}); (void)back;
    return 0;
}
