// Standalone check: `<cognitive/tensor/tensor.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/tensor/tensor.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto c = a + a; auto d = a.matmul(b); auto e = a.sin(); (void)c; (void)d; (void)e;
    return 0;
}
