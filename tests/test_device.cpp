// tensor::device() and tensor::to(): the syntax only, tensors stay on the CPU.
#include <cognitive/tensor/core.hpp>

#include <stdexcept>

#include "check.hpp"

using cognitive::tensor;
namespace device = cognitive::device;

int main() {
    const tensor<float> x({1.0f, 2.0f, 3.0f});
    CHECK(x.device() == device::kind::cpu);
    CHECK(x.to<device::kind::cpu>().shares_storage_with(x));
    CHECK(device::to_string(device::kind::opencl) == "opencl");
    return test::exit_code();
}
