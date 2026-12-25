// Standalone check: `<cognitive/ops/factorizations.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/factorizations.hpp>

int main() {
    using cognitive::tensor;
    const tensor<double> a = tensor<double>::eye(3, 3);
    (void)a.cholesky(); (void)a.qr(); (void)a.lu();
    return 0;
}
