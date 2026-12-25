// Standalone check: `<cognitive_learn/functional/convolution.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and run a convolution (the program has to link).
#include <cognitive_learn/functional/convolution.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> x = tensor<float>::ones({1, 1, 4, 4});
    tensor<float> w = tensor<float>::ones({1, 1, 2, 2});
    auto y = cognitive::conv2d(x, w);
    auto z = cognitive::conv2d<cognitive::backend::native>(x, w, cognitive::conv2d_options{.stride = {2, 2}});
    (void)y; (void)z;
    return 0;
}
