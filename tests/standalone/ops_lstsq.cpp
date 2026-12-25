// Standalone check: `<cognitive/ops/lstsq.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/lstsq.hpp>

int main() {
    using cognitive::tensor;
    const tensor<double> a = tensor<double>::eye(3, 3);
    (void)a.lstsq(a);
    return 0;
}
