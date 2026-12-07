// Standalone check: `<cognitive/ops/arithmetic.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/arithmetic.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto c = a + b * 2.0f - a / b; (void)c;
    return 0;
}
