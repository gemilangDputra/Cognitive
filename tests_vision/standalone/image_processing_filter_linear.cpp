// Standalone check: `<cognitive_vision/image_processing/filter/linear.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/filter/linear.hpp>
#include <cognitive_vision/image/image.hpp>

int main() {
    using namespace cognitive::vision;
    using namespace cognitive::vision::filter;
    const image img = image::full(4, 4, 3, 128.0f);
    (void)img;
    auto k = cognitive::tensor<float>::ones({3}); auto f = filter_separable(img, k, k); (void)f;
    return 0;
}
