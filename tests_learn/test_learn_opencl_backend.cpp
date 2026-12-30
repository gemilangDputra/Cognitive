// OpenCL tensors ignore the backend argument; the new losses match the CPU values.
#include <cognitive/tensor/tensor.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive/ops/opencl.hpp>
#include <cognitive_learn/functional/conv.hpp>
#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/functional/rnn_layer.hpp>
#include <cognitive_learn/loss/focal.hpp>
#include <cognitive_learn/loss/hinge.hpp>
#include <cognitive_learn/loss/log_cosh.hpp>
#include <cmath>
#include <iostream>
#include <vector>
#include "check.hpp"
using namespace cognitive;
namespace L = cognitive::learn::loss;
constexpr auto G = device::kind::opencl;
int main() {
    using T = tensor<float>;
    const T x = T::from_flat({1, 1, 4, 4}, std::vector<float>(16, 0.5f)), w = T::from_flat({1, 1, 3, 3}, std::vector<float>(9, 1.0f));
    const auto gx = x.to<G>(), gw = w.to<G>();
    CHECK(std::abs(conv2d<backend::blas>(gx, gw).to<device::kind::cpu>().at({0, 0, 0, 0}) - 4.5f) < 1e-5f);
    CHECK(std::abs(max_pool2d<backend::onednn>(gx, {}).to<device::kind::cpu>().at({0, 0, 0, 0}) - 0.5f) < 1e-5f);
    const auto a = T::from_flat({2, 2}, std::vector<float>{1, 2, 3, 4}).to<G>();
    CHECK(std::abs(a.matmul<backend::eigen>(a).to<device::kind::cpu>().at({0, 0}) - 7.0f) < 1e-5f);
    const std::vector<float> z{-1.5f, 0.2f, 2.0f};
    const T p = T::from_flat({3}, z), bits = T::from_flat({3}, std::vector<float>{1, 0, 1});
    const T sign = T::from_flat({3}, std::vector<float>{1, -1, 1});
    CHECK(std::abs(L::focal(p.to<G>(), bits.to<G>()).to<device::kind::cpu>().item() - L::focal(p, bits).item()) < 1e-5f);
    CHECK(std::abs(L::hinge(p.to<G>(), sign.to<G>()).to<device::kind::cpu>().item() - L::hinge(p, sign).item()) < 1e-5f);
    CHECK(std::abs(L::log_cosh(p.to<G>(), bits.to<G>()).to<device::kind::cpu>().item() - L::log_cosh(p, bits).item()) < 1e-5f);
    return test::exit_code();
}
