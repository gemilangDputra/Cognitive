// The gradient of a product on a named backend runs on that backend too.
#include <cognitive/cognitive.hpp>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "check.hpp"
namespace c = cognitive;
namespace be = cognitive::backend;
using H = c::tensor<float>;

H ramp(const c::shape_t& shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
    return H::from_flat(shape, v);
}

bool close(const H& x, const H& y) {
    if (x.shape() != y.shape()) return false;
    const auto a = x.copy().flatten(), b = y.copy().flatten();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::abs(a.at({i}) - b.at({i})) > 1e-3f * (1.0f + std::abs(b.at({i})))) return false;
    return true;
}

template<be::selector B>
void gradients(const c::shape_t& as, const c::shape_t& bs, be::kind expected) {
    H a = ramp(as), b = ramp(bs), ra = ramp(as), rb = ramp(bs);
    for (H* t : {&a, &b, &ra, &rb}) t->set_requires_grad(true);
    c::matmul<be::native>(ra, rb).sum().backward();
    auto loss = c::matmul<B>(a, b).sum();   // the gradient of sum() is an expanded (stride 0) view
    be::note(be::kind::none);
    loss.backward();
    if (be::last_used() != expected)
        std::printf("expected %s, gradient ran on %s\n", std::string(be::to_string(expected)).c_str(),
                    std::string(be::to_string(be::last_used())).c_str());
    CHECK(be::last_used() == expected);
    CHECK(close(*a.grad(), *ra.grad()));
    CHECK(close(*b.grad(), *rb.grad()));
}

template<be::selector B>
void all_shapes(be::kind k) {
    gradients<B>({3, 4}, {4, 5}, k);
    gradients<B>({64, 64}, {64, 64}, k);      // large enough for `automatic` to leave native
    gradients<B>({2, 3, 4}, {4, 5}, k);       // batch against a matrix
    gradients<B>({4}, {4, 5}, k);             // vector . matrix
    gradients<B>({3, 4}, {4}, k);             // matrix . vector
    gradients<B>({4}, {4}, k);                // dot
}

// Element-wise products, unary math and clamp: the gradient runs on the forward backend as well.
template<be::selector B>
void elementwise_gradients(be::kind expected) {
    int index = 0;
    const auto run = [&](auto&& op) {
        H a = ramp({3, 4});
        a.set_requires_grad(true);
        auto loss = op(a).sum();
        be::note(be::kind::none);
        loss.backward();
        if (be::last_used() != expected) std::printf("elementwise op %d: expected %s got %s\n", index, std::string(be::to_string(expected)).c_str(), std::string(be::to_string(be::last_used())).c_str());
        CHECK(be::last_used() == expected);
        ++index;
    };
    run([](const H& a) { return c::multiply<B>(a, H::full({3, 4}, 3.f)); });
    run([](const H& a) { return c::divide<B>(a, H::full({3, 4}, 2.f)); });
    run([](const H& a) { return c::exp<B>(a); });
    run([](const H& a) { return c::clamp<B>(a, -0.5f, 0.5f); });
}

int main() {
    all_shapes<be::native>(be::kind::native);
    if constexpr (c::config::has_blas) all_shapes<be::blas>(be::kind::blas);
    if constexpr (c::config::has_eigen) all_shapes<be::eigen>(be::kind::eigen);
    if constexpr (c::config::has_onednn) all_shapes<be::onednn>(be::kind::onednn);
    if constexpr (c::config::has_eigen) elementwise_gradients<be::eigen>(be::kind::eigen);
    if constexpr (c::config::has_onednn) elementwise_gradients<be::onednn>(be::kind::onednn);
    return test::exit_code();
}
