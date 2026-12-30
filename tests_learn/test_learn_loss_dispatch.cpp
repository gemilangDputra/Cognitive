// Losses on a named backend: the values match the automatic path, and the backend that ran is recorded.
#include <cognitive_learn/loss/binary_cross_entropy.hpp>
#include <cognitive_learn/loss/huber.hpp>
#include <cognitive_learn/loss/mae.hpp>
#include <cognitive_learn/loss/mse.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "check.hpp"

namespace c = cognitive;
namespace be = cognitive::backend;
namespace loss = cognitive::learn::loss;
using H = c::tensor<float>;

static H values(const c::shape_t& shape, int seed) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i * 7 + seed) * 0.61f) * 2.0f;
    return H::from_flat(shape, v);
}

static bool same(const H& x, const H& y, float tol = 1e-4f) {
    if (x.shape() != y.shape()) return false;
    const H a = x.copy().flatten(), b = y.copy().flatten();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(std::abs(a.at({i}) - b.at({i})) <= tol * (1.0f + std::abs(b.at({i}))))) return false;
    return true;
}

template<class F>
static bool throws(F&& f) {
    try { (void)f(); } catch (const std::exception&) { return true; }
    return false;
}

static void test_mse() {
    const H p = values({4, 5}, 1), t = values({4, 5}, 2);
    const H want_mean = loss::mse(p, t), want_sum = loss::mse(p, t, loss::reduction::sum);
    const H want_none = loss::mse(p, t, loss::reduction::none);

    if constexpr (c::config::has_blas) {
        CHECK(same(loss::mse<be::blas>(p, t, loss::reduction::sum), want_sum));
        CHECK(same(loss::mse<be::blas>(p, t), want_mean));
        be::note(be::kind::none);
        (void)loss::mse<be::blas>(p, t, loss::reduction::sum);
        CHECK(be::last_used() == be::kind::blas);
        // BLAS cannot form the per-element squares: refused, not silently computed elsewhere.
        CHECK(throws([&] { return loss::mse<be::blas>(p, t, loss::reduction::none); }));
    }
    if constexpr (c::config::has_eigen) {
        be::note(be::kind::none);
        CHECK(same(loss::mse<be::eigen>(p, t, loss::reduction::none), want_none));
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(loss::mse<be::eigen>(p, t), want_mean));
        CHECK(same(loss::mse<be::eigen>(p, t, loss::reduction::sum), want_sum));
        be::note(be::kind::none);
        (void)loss::mse<be::eigen>(p, t);
        CHECK(be::last_used() == be::kind::eigen);
    }
    if constexpr (c::config::has_onednn) {
        be::note(be::kind::none);
        CHECK(same(loss::mse<be::onednn>(p, t, loss::reduction::none), want_none));
        CHECK(be::last_used() == be::kind::onednn);
        be::note(be::kind::none);
        CHECK(same(loss::mse<be::onednn>(p, t), want_mean));
        CHECK(be::last_used() == be::kind::onednn);
    }
    CHECK(same(loss::mse<be::native>(p, t), want_mean));
}

static void test_mae() {
    const H p = values({3, 4}, 3), t = values({3, 4}, 4);
    CHECK(same(loss::mae<be::native>(p, t), loss::mae(p, t)));
    if constexpr (c::config::has_onednn) {
        be::note(be::kind::none);
        CHECK(same(loss::mae<be::onednn>(p, t, loss::reduction::none), loss::mae(p, t, loss::reduction::none)));
        CHECK(be::last_used() == be::kind::onednn);
    }
    // abs has no BLAS routine
    if constexpr (c::config::has_blas) CHECK(throws([&] { return loss::mae<be::blas>(p, t, loss::reduction::none); }));
}

// Value and gradient of `f<B>` against the automatic path.
template<class Named, class Plain>
static void check_gradient(const char* name, const H& p0, Named named, Plain plain) {
    H a = p0.copy(), b = p0.copy();
    a.set_requires_grad(true);
    b.set_requires_grad(true);
    H x = named(a), y = plain(b);
    const bool value = same(x.detach(), y.detach());
    x.backward();
    y.backward();
    const bool grad = same(*a.grad(), *b.grad());
    if (!value || !grad) std::printf("mismatch: %s\n", name);
    CHECK(value);
    CHECK(grad);
}

template<be::selector B>
static void test_composites() {
    const H p = values({3, 4}, 5), t = values({3, 4}, 6);
    std::vector<float> qv(12), lv(12);
    for (std::size_t i = 0; i < 12; ++i) {
        qv[i] = 0.5f + std::sin(static_cast<float>(i) * 0.9f) * 0.4f;   // probabilities in (0, 1)
        lv[i] = static_cast<float>(i % 2);
    }
    const H q = H::from_flat({3, 4}, qv), labels = H::from_flat({3, 4}, lv);
    check_gradient("mse", p, [&](const H& x) { return loss::mse<B>(x, t); },
                   [&](const H& x) { return loss::mse(x, t); });
    check_gradient("mae", p, [&](const H& x) { return loss::mae<B>(x, t); },
                   [&](const H& x) { return loss::mae(x, t); });
    check_gradient("huber", p, [&](const H& x) { return loss::huber<B>(x, t); },
                   [&](const H& x) { return loss::huber(x, t); });
    check_gradient("bce", q, [&](const H& x) { return loss::binary_cross_entropy<B>(x, labels); },
                   [&](const H& x) { return loss::binary_cross_entropy(x, labels); });
    check_gradient("bce logits", p, [&](const H& x) { return loss::binary_cross_entropy_with_logits<B>(x, labels); },
                   [&](const H& x) { return loss::binary_cross_entropy_with_logits(x, labels); });
}

// `native` is strict: large inputs, which `automatic` hands to oneDNN / Eigen, must stay on the native kernels
// in the forward call and in the backward pass. `strict_backward` is false where one tensor is used twice: the
// autograd engine then adds the two gradients with `operator +`, which is `automatic`.
template<class Loss>
static void check_native(const char* name, const H& p0, Loss f, bool strict_backward = true) {
    H p = p0.copy();
    p.set_requires_grad(true);
    be::note(be::kind::none);
    H out = f(p);
    const bool forward = be::last_used() == be::kind::native;
    be::note(be::kind::none);
    out.backward();
    const bool backward = be::last_used() == be::kind::native || be::last_used() == be::kind::none;
    if (!forward || (strict_backward && !backward)) std::printf("native left the native kernels: %s\n", name);
    CHECK(forward);
    if (strict_backward) CHECK(backward);
}

static void test_native_is_strict() {
    const std::size_t n = be::onednn_min_elements * 2;
    const H p = H::full({n}, 0.3f), t = H::full({n}, 0.6f);
    check_native("mse", p, [&](const H& x) { return loss::mse<be::native>(x, t); }, false);
    check_native("mae", p, [&](const H& x) { return loss::mae<be::native>(x, t); });
    check_native("huber", p, [&](const H& x) { return loss::huber<be::native>(x, t); });
    check_native("bce", p, [&](const H& x) { return loss::binary_cross_entropy<be::native>(x, t); });
    check_native("bce logits", p, [&](const H& x) { return loss::binary_cross_entropy_with_logits<be::native>(x, t); }, false);
}

int main() {
    test_native_is_strict();
    test_mse();
    test_mae();
    test_composites<be::native>();
    if constexpr (c::config::has_eigen) test_composites<be::eigen>();
    if constexpr (c::config::has_onednn) test_composites<be::onednn>();
    if constexpr (c::config::has_blas) CHECK(throws([&] { return loss::huber<be::blas>(values({3}, 1), values({3}, 2)); }));
    return test::exit_code();
}
