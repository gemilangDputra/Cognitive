// Standalone check: `<cognitive/ops/unary_extra.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/unary_extra.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto c = a.sigmoid(); auto d = a.cbrt(); (void)c; (void)d;
    return 0;
}
