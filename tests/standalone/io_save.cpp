// Standalone check: `<cognitive/io/save.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and save them (the program has to link).
#include <sstream>
#include <cognitive/io/save.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> a = tensor<float>::ones({2, 2});
    tensor<int> b({1, 2, 3});
    std::ostringstream out(std::ios::binary);
    cognitive::save(a, out);
    cognitive::save(b, out);
    return out.str().empty() ? 1 : 0;
}
