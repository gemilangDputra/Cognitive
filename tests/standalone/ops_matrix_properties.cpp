// Standalone check: `<cognitive/ops/matrix_properties.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and use what the header offers (the program has to link).
#include <cognitive/ops/matrix_properties.hpp>

int main() {
    using cognitive::tensor;
    const tensor<double> a = tensor<double>::eye(3, 3);
    (void)a.trace(); (void)a.rank(); (void)a.rank(1e-9); (void)a.cond();
    return 0;
}
