// OpenCL comparisons, logic, argmax, norms, joins, diag, pow and printing against the CPU tensor.
// Skips when there is no device.
#include <cognitive/cognitive.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "check.hpp"
namespace c = cognitive;
template<class T> using Gpu = c::tensor<T, c::device::kind::opencl>;
using G = Gpu<float>;
using H = c::tensor<float>;

// Same shape and values (NaN equals NaN); `b` may have another element type (mask against bool).
template<class A, class B>
bool same(const Gpu<A>& gpu, const c::tensor<B>& cpu, double tolerance = 1e-4) {
    const auto a = gpu.to_host();
    if (a.shape() != cpu.shape()) return false;
    const auto x = a.flatten();
    const auto y = cpu.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double u = static_cast<double>(x.at({i})), v = static_cast<double>(y.at({i}));
        if (std::isnan(u) || std::isnan(v)) { if (std::isnan(u) != std::isnan(v)) return false; continue; }
        if (u != v && !(std::abs(u - v) <= tolerance * (1.0 + std::abs(v)))) return false;
    }
    return true;
}

template<class F>
bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    if (c::device::opencl::devices().empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    const H ha({{1.f, -2.f, 3.f, 0.f}, {3.f, nan, 0.1f, -inf}, {0.f, 5.f, 5.f, 2.f}});
    const H hb({1.f, 2.f, 0.1f, 0.f});
    const G a = G::from_host(ha), b = G::from_host(hb);

    // ---- comparisons: tensor, broadcast, number on either side ----
    CHECK(same(a == b, ha == hb));
    CHECK(same(a != b, ha != hb));
    CHECK(same(a < b, ha < hb));
    CHECK(same(a > b, ha > hb));
    CHECK(same(a <= b, ha <= hb));
    CHECK(same(a >= b, ha >= hb));
    CHECK(same(a == 3, ha == 3));
    CHECK(same(a != 0.f, ha != 0.f));
    CHECK(same(a > 0, ha > 0));
    CHECK(same(2.f < a, 2.f < ha));
    CHECK(same(2.f >= a, 2.f >= ha));
    // a double that is not a float: compared by value, as on the CPU
    for (const double s : {0.1, -0.1, 1e300, -1e300, static_cast<double>(nan), static_cast<double>(inf)}) {
        CHECK(same(a == s, ha == s));
        CHECK(same(a != s, ha != s));
        CHECK(same(a < s, ha < s));
        CHECK(same(a > s, ha > s));
        CHECK(same(a <= s, ha <= s));
        CHECK(same(a >= s, ha >= s));
    }
    // integers against fractions and out-of-range numbers
    const c::tensor<std::int8_t> hi({-128, -3, 2, 3, 127});
    const auto gi = Gpu<std::int8_t>::from_host(hi);
    for (const double s : {2.5, -2.5, 2.0, 127.5, -128.5, 1000.0, -1000.0}) {
        CHECK(same(gi == s, hi == s));
        CHECK(same(gi != s, hi != s));
        CHECK(same(gi < s, hi < s));
        CHECK(same(gi > s, hi > s));
        CHECK(same(gi <= s, hi <= s));
        CHECK(same(gi >= s, hi >= s));
    }
    CHECK(same(gi < 1000, hi < 1000));
    CHECK(same(gi > -1000, hi > -1000));
    const auto gu = Gpu<std::uint32_t>::full({2}, 5u);
    CHECK((gu > -1).all());                 // by value, not the C++ unsigned conversion

    // ---- logic ----
    CHECK(same(a && b, ha && hb));
    CHECK(same(a || b, ha || hb));
    CHECK(same(!a, !ha));
    CHECK(same(a && true, ha && true));
    CHECK(same(0 || a, 0 || ha));
    CHECK(same((a > 0) & (a < 4), (ha > 0) & (ha < 4)));
    CHECK(same((a > 0) | (a < 0), (ha > 0) | (ha < 0)));
    CHECK(same((a > 0) ^ (a < 4), (ha > 0) ^ (ha < 4)));
    CHECK(same(Gpu<int>({6, 5}) & 3, c::tensor<int>({2, 1})));
    CHECK(a.any() && !a.all());
    CHECK(G::zeros({0}).all() && !G::zeros({0}).any());
    CHECK(same(a.all(0), ha.all(0)));
    CHECK(same(a.any(1, true), ha.any(1, true)));
    CHECK(same(G::zeros({0, 3}).all(0), H::zeros({0, 3}).all(0)));

    // ---- mask to numbers ----
    CHECK(same((b > 0).astype<float>() * b, H({1.f, 2.f, 0.1f, 0.f})));
    CHECK((G::ones({1000}) > 0).astype<std::int64_t>().sum().item() == 1000);

    // ---- argmax / argmin ----
    CHECK(same(a.argmax(), ha.argmax()));
    CHECK(same(a.argmin(), ha.argmin()));
    for (const int d : {0, 1, -1}) {
        CHECK(same(a.argmax(d), ha.argmax(d)));
        CHECK(same(a.argmin(d, true), ha.argmin(d, true)));
    }
    CHECK(same(c::argmax(a.transpose(0, 1)), c::argmax(ha.transpose(0, 1))));
    // larger than the number of work groups, with ties
    std::vector<float> values(5000);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>((i * 37) % 101);
    const H hbig = H::from_flat({50, 100}, values);
    const G big = G::from_host(hbig);
    CHECK(same(big.argmax(), hbig.argmax()));
    CHECK(same(big.argmin(), hbig.argmin()));
    CHECK(same(big.transpose(0, 1).argmax(), hbig.transpose(0, 1).argmax()));
    CHECK(throws([] { G::zeros({0}).argmax(); }));

    // ---- norm / length / distance, values and gradients ----
    const std::vector<float> data{1.f, -2.f, 3.f, 0.f, 0.f, 0.f, -3.f, 3.f, 0.5f};
    for (const double p : {0.0, 1.0, 2.0, 3.0, 0.5, -1.0, static_cast<double>(inf), -static_cast<double>(inf)}) {
        {
            H h = H::from_flat({3, 3}, data, c::autograd::requires_grad);
            G g = G::from_flat({3, 3}, data, c::autograd::requires_grad);
            auto hn = h.norm(p);
            auto gn = g.norm(p);
            CHECK(same(gn, hn));
            hn.backward();
            gn.backward();
            CHECK(same(*g.grad(), *h.grad()));
        }
        for (const bool keep : {false, true}) {
            H h = H::from_flat({3, 3}, data, c::autograd::requires_grad);
            G g = G::from_flat({3, 3}, data, c::autograd::requires_grad);
            const auto hn = h.norm(p, 1, keep);
            const auto gn = g.norm(p, 1, keep);
            CHECK(same(gn, hn));
            hn.sum().backward();
            gn.sum().backward();
            CHECK(same(*g.grad(), *h.grad()));
        }
        CHECK(same(a.norm(p), ha.norm(p)));
    }
    CHECK(same(a.length(0), ha.length(0)));
    CHECK(same(c::distance(a, b), c::distance(ha, hb)));
    CHECK(same(a.distance(b, 1.0, 1), ha.distance(hb, 1.0, 1)));
    CHECK(same(b.distance(1.f), hb.distance(H::full({}, 1.f))));

    // ---- cat / stack ----
    const H hc({{1.f, 2.f}, {3.f, 4.f}}), hd({{5.f, 6.f}, {7.f, 8.f}});
    const G gc = G::from_host(hc), gd = G::from_host(hd);
    for (const int d : {0, 1, -1}) {
        CHECK(same(c::cat({gc, gd}, d), c::cat({hc, hd}, d)));
        CHECK(same(gc.stack(gd, d), hc.stack(hd, d)));
    }
    CHECK(same(c::stack({gc, gd, gc}, 2), c::stack({hc, hd, hc}, 2)));
    CHECK(same(c::cat(std::vector<G>{gc.transpose(0, 1), gd}), c::cat({hc.transpose(0, 1), hd})));
    CHECK(throws([&] { c::cat({gc, b}); }));
    CHECK(throws([] { c::cat(std::vector<G>{}); }));
    {
        H x({1.f, 2.f}, c::autograd::requires_grad), y({3.f, 4.f, 5.f}, c::autograd::requires_grad);
        G u({1.f, 2.f}, c::autograd::requires_grad), v({3.f, 4.f, 5.f}, c::autograd::requires_grad);
        c::cat({x, y}).square().sum().backward();
        c::cat({u, v}).square().sum().backward();
        CHECK(same(*u.grad(), *x.grad()) && same(*v.grad(), *y.grad()));
        u.zero_grad();
        c::stack({u, u * 3.f}).sum().backward();
        CHECK(same(*u.grad(), H({4.f, 4.f})));
    }

    // ---- diag ----
    CHECK(same(c::diag(b), c::diag(hb)));
    CHECK(same(c::diag(b, 2), c::diag(hb, 2)));
    CHECK(same(G::diag(b, -1), H::diag(hb, -1)));
    CHECK(same(G::diag({1.f, 2.f}), H::diag({1.f, 2.f})));
    CHECK(same(c::diag(a, 1), c::diag(ha, 1)));
    {
        H x({1.f, 2.f}, c::autograd::requires_grad);
        G u({1.f, 2.f}, c::autograd::requires_grad);
        c::diag(x, 1).square().sum().backward();
        c::diag(u, 1).square().sum().backward();
        CHECK(same(*u.grad(), *x.grad()));
    }

    // ---- pow / maximum / minimum with numbers ----
    const H hp({1.f, 2.f, 3.f});
    const G p({1.f, 2.f, 3.f});
    CHECK(same(p.pow(2.f), hp.pow(2.f)));
    CHECK(same(c::pow(p, 2), c::pow(hp, 2)));
    CHECK(same(c::pow(2.f, p), c::pow(2.f, hp)));
    CHECK(same(p.pow(p), hp.pow(hp)));
    CHECK(same(p.maximum(2.f), hp.maximum(2.f)));
    CHECK(same(c::minimum(2.f, p), c::minimum(2.f, hp)));
    CHECK(same(c::maximum(p, 2), c::maximum(hp, 2)));
    {
        G q = p.copy();
        q.pow_(2);
        CHECK(same(q, H({1.f, 4.f, 9.f})));
        G u({1.f, 2.f}, c::autograd::requires_grad);
        u.pow(3.f).sum().backward();
        CHECK(same(*u.grad(), H({3.f, 12.f})));
    }

    // ---- printing: the same text as the CPU tensor ----
    const auto text = [](const auto& t) { std::ostringstream os; os << t; return os.str(); };
    CHECK(text(a) == text(ha));
    CHECK(text(a.transpose(0, 1)) == text(ha.transpose(0, 1)));
    CHECK(text(G::zeros({0, 2})) == text(H::zeros({0, 2})));
    CHECK(text(b > 0) == "tensor([1, 1, 1, 0])");
    CHECK(text(a.argmax(1)) == text(ha.argmax(1)));
    CHECK(text(G({1.f}, c::autograd::requires_grad)).find("requires_grad=true") != std::string::npos);
    std::printf("%s\n%s\n", text(a).c_str(), text(a > 0).c_str());

    return test::exit_code();
}
