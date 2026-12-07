// Standalone check: `<cognitive/ops/pairwise.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/pairwise.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto c = a.maximum(b); auto d = a.minimum(b); (void)c; (void)d;
    return 0;
}
