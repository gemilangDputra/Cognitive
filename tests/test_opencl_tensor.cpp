// The OpenCL tensor: math, views, autograd and the kernel cache. Skips when there is no device.
#include <cognitive/tensor/core.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "check.hpp"
namespace c = cognitive;
using G = c::tensor<float, c::device::kind::opencl>;
int main() {
    if (c::device::opencl::devices().empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    G a({{1.f,2.f},{3.f,4.f}}, c::autograd::requires_grad);
    G b({{5.f,6.f},{7.f,8.f}});
    CHECK(c::matmul(a,b).at({1,1}) == 50.f);
    CHECK((a + 1.f).at({0,0}) == 2.f);
    CHECK(a.sum(0).at({1}) == 6.f);
    CHECK(a.transpose(0,1)(0,1) == 3.f);
    (a * a).sum().backward();
    CHECK(a.grad()->at({1,0}) == 6.f);
    a.zero_grad(); c::matmul(a,b).mean().backward();
    CHECK(std::abs(a.grad()->at({0,0}) - 2.75f) < 1e-5f);
    G z = G::zeros({0}); CHECK(z.sum().item() == 0.f);
    for (int i = 0; i < 20; ++i) { auto ctx = c::device::opencl::context::create(); c::device::opencl::cached_task(ctx, "tensor.cl", "fill", "-DT=float -DOP=0 -DCOGNITIVE_FLOATING"); }
    return test::exit_code();
}
