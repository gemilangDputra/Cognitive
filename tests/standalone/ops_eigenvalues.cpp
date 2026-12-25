// Standalone check: `<cognitive/ops/eigenvalues.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/eigenvalues.hpp>

int main() {
    using cognitive::tensor;
    const tensor<double> a = tensor<double>::eye(3, 3);
    (void)a.eig(); (void)a.eigvals(); (void)a.eigh(); (void)a.eigvalsh(); (void)a.schur();
    return 0;
}
