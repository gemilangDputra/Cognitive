// Standalone check: `<cognitive/tensor/core.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/tensor/core.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto c = a.copy(); auto t = a.transpose(0, 1); auto r = a.reshape({4}); a.fill(2.0f); auto s = a + b; (void)c; (void)t; (void)r; (void)s;
    return 0;
}
