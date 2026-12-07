// Standalone check: `<cognitive/ops/linalg.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/linalg.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    tensor<bool> x = tensor<bool>::ones({2, 2});
    (void)a; (void)b; (void)x;
    auto d = a.det(); auto i = a.inv(); auto s = a.solve(b); (void)d; (void)i; (void)s;
    return 0;
}
