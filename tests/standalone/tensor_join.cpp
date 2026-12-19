// Standalone check: `<cognitive/tensor/join.hpp>` on top of core.hpp is enough to join tensors (the program has to link).
#include <cognitive/tensor/join.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<float> b = tensor<float>::ones({2, 2});
    auto c = a.cat(b, 0);
    auto s = a.stack(b, 1);
    a.stack_(b, 0);
    (void)c; (void)s;
    return 0;
}
