// Tiled matmul, multi-level reductions, scalar and contiguous kernels, device factories, element writes and
// to<device>, checked against the CPU tensor. Skips when there is no device.
#include <cognitive/cognitive.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "check.hpp"
namespace c = cognitive;
constexpr auto cl = c::device::kind::opencl;
constexpr auto host = c::device::kind::cpu;
using G = c::tensor<float, cl>;
using H = c::tensor<float>;

template<class T>
bool same(const c::tensor<T, cl>& gpu, const c::tensor<T>& cpu, double tolerance = 1e-4) {
    const auto a = gpu.to_host();
    if (a.shape() != cpu.shape()) return false;
    const auto x = a.copy().flatten();
    const auto y = cpu.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double u = static_cast<double>(x.at({i})), v = static_cast<double>(y.at({i}));
        if (std::isnan(u) || std::isnan(v)) { if (std::isnan(u) != std::isnan(v)) return false; continue; }
        if (u != v && !(std::abs(u - v) <= tolerance * (1.0 + std::abs(v)))) return false;
    }
    return true;
}
template<class F> bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

int main() {
    if (c::device::opencl::devices().empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    c::random::seed(1);
    // Run the tiled kernel on any device, so that a CPU-only machine tests it too.
#ifdef _WIN32
    _putenv_s("COGNITIVE_OPENCL_MATMUL", "tiled");
#else
    setenv("COGNITIVE_OPENCL_MATMUL", "tiled", 1);
#endif

    // matmul: sizes around the tile edges, batches, transposed operands, vectors, integers
    for (const auto& s : {std::array<std::size_t, 3>{64, 64, 64}, {65, 63, 33}, {17, 200, 31}, {5, 7, 1000},
                          {300, 4, 17}, {3, 3, 3}}) {
        const H a = H::rand({s[0], s[2]}, -1.f, 1.f), b = H::rand({s[2], s[1]}, -1.f, 1.f);
        CHECK(same(a.to<cl>().matmul(b.to<cl>()), a.matmul(b)));
    }
    {
        const H a = H::rand({2, 1, 40, 37}), b = H::rand({3, 41, 37});
        CHECK(same(a.to<cl>().matmul(b.to<cl>().transpose(1, 2)), a.matmul(b.transpose(1, 2))));
        const H v = H::rand({5000}), m = H::rand({5000, 40});
        CHECK(same(v.to<cl>().matmul(m.to<cl>()), v.matmul(m), 1e-3));
        const auto i = c::tensor<std::int32_t>::randint(-9, 9, {50, 60});
        const auto j = c::tensor<std::int32_t>::randint(-9, 9, {60, 45});
        CHECK(same(i.to<cl>().matmul(j.to<cl>()), i.matmul(j), 0));
    }

    // reductions: more elements than one level, few long lanes, NaN, ties
    {
        const H x = H::rand({3, 100003});
        const G g = x.to<cl>();
        CHECK(same(g.sum(), x.sum(), 1e-3));
        CHECK(same(g.mean(), x.mean(), 1e-3));
        CHECK(same(g.max(), x.max()));
        CHECK(same(g.min(), x.min()));
        CHECK(same(g.sum(1), x.sum(1), 1e-3));
        CHECK(same(g.sum(0), x.sum(0)));
        CHECK(same(g.max(1, true), x.max(1, true)));
        CHECK(same(g.mean(1), x.mean(1), 1e-3));
        CHECK(g.argmax().item() == x.argmax().item());
        CHECK(g.argmin(1).at({2}) == x.argmin(1).at({2}));
        G t = G::zeros({2, 70000});
        t(0, 123) = 5.f;
        t(0, 60000) = 5.f;
        t(1, 69999) = std::numeric_limits<float>::quiet_NaN();
        CHECK(t.argmax(1).at({0}) == 123);
        CHECK(t.argmax(1).at({1}) == 69999);
        CHECK(std::isnan(t.max().item()));
        const auto wide = c::tensor<std::int64_t, cl>::arange(1000000);
        CHECK(wide.sum().item() == 499999500000LL);
    }

    // numbers, both orders, contiguous / strided / column-major views
    {
        const H x = H::rand({31, 17}, 0.5f, 2.f);
        const G g = x.to<cl>();
        CHECK(same(g * 2.f, x * 2.f));
        CHECK(same(3.f - g, 3.f - x));
        CHECK(same(3.f / g, 3.f / x));
        CHECK(same(g.transpose(0, 1) + 1.f, x.transpose(0, 1) + 1.f));
        CHECK(same(g.slice(0, 4, 9) * g.slice(0, 4, 9), x.slice(0, 4, 9) * x.slice(0, 4, 9)));
        CHECK(same(g.transpose(0, 1) - g.transpose(0, 1), x.transpose(0, 1) - x.transpose(0, 1)));
        for (std::size_t i = 0; i < 31; ++i) CHECK((g > 1.f).at({i, 3}) == (x.at({i, 3}) > 1.f ? 1 : 0));
        CHECK(same(c::pow(2.f, g), c::pow(2.f, x)));
        CHECK(same(g.clamp(0.8f, 1.2f), x.clamp(0.8f, 1.2f)));
        G w = g.copy();
        w.select(1, 2) *= 10.f;
        H v = x.copy();
        v.select(1, 2) *= 10.f;
        CHECK(same(w, v));
        const G col = G::from_host(H::zeros({3, 4}, c::layout::column_major)) + 1.f;
        CHECK(col.at({2, 3}) == 1.f);
    }

    // gradients with a number
    {
        const auto check = [](auto op) {
            H x({0.5f, 1.f, 1.5f}, c::autograd::requires_grad);
            G g({0.5f, 1.f, 1.5f}, c::autograd::requires_grad);
            op(x).sum().backward();
            op(g).sum().backward();
            return same(*g.grad(), *x.grad());
        };
        CHECK(check([](const auto& t) { return t * 3.f; }));
        CHECK(check([](const auto& t) { return 3.f - t; }));
        CHECK(check([](const auto& t) { return 3.f / t; }));
        CHECK(check([](const auto& t) { return t / 3.f; }));
        CHECK(check([](const auto& t) { return t.pow(3.f); }));
        CHECK(check([](const auto& t) { return c::pow(2.f, t); }));
        CHECK(check([](const auto& t) { return t.maximum(1.f); }));
        CHECK(check([](const auto& t) { return c::minimum(1.f, t); }));
        CHECK(check([](const auto& t) { return t.clamp(0.7f, 1.2f); }));
    }

    // factories
    {
        CHECK(same(G::arange(1.f, 20.f, 0.25f), H::arange(1.f, 20.f, 0.25f), 1e-6));
        CHECK(same(G::arange(10.f, 0.f, -3.f), H::arange(10.f, 0.f, -3.f), 1e-6));
        CHECK(same(G::linspace(-1.f, 1.f, 101), H::linspace(-1.f, 1.f, 101), 1e-6));
        CHECK(same(G::linspace(0.f, 1.f, 8, false), H::linspace(0.f, 1.f, 8, false), 1e-6));
        CHECK(same(c::tensor<std::int16_t, cl>::arange(-5, 9, 4), c::tensor<std::int16_t>::arange(-5, 9, 4), 0));
        CHECK(same(G::eye(5), H::eye(5)));
        const G e = G::eye(4, 7, -2, c::layout::column_major);
        CHECK(e.at({2, 0}) == 1.f && e.at({3, 1}) == 1.f && e.sum().item() == 2.f);
        CHECK(same(G::eye(3, 3, 9), H::eye(3, 3, 9)));
        c::random::seed(7);
        const G a = G::rand({100000}, -2.f, 2.f), n = G::randn({100000}, 1.f, 3.f);
        CHECK(a.min().item() >= -2.f && a.max().item() < 2.f && std::abs(a.mean().item()) < 0.02f);
        const float mean = n.mean().item();
        CHECK(std::abs(mean - 1.f) < 0.05f);
        CHECK(std::abs(std::sqrt((n - mean).square().mean().item()) - 3.f) < 0.05f);
        const auto r = c::tensor<std::int8_t, cl>::randint(-3, 4, {10000});
        CHECK(r.min().item() == -3 && r.max().item() == 3);
        c::random::seed(7);
        CHECK(same(G::rand({100000}, -2.f, 2.f), a.to<host>(), 0));
        CHECK(!same(G::rand({100000}, -2.f, 2.f), a.to<host>(), 0));
    }

    // double precision and odd sizes of the random factories
    if (c::device::opencl::default_context()->device().extensions.find("cl_khr_fp64") != std::string::npos) {
        using D = c::tensor<double, cl>;
        const c::tensor<double> a = c::tensor<double>::rand({40, 35}), b = c::tensor<double>::rand({35, 41});
        CHECK(same(a.to<cl>().matmul(b.to<cl>()), a.matmul(b), 1e-12));
        CHECK(same(D::arange(0.0, 1.0, 0.1), c::tensor<double>::arange(0.0, 1.0, 0.1), 1e-14));
        const D r = D::rand({7}), n = D::randn({10001});
        CHECK(r.min().item() >= 0.0 && r.max().item() < 1.0);
        CHECK(std::abs(n.mean().item()) < 0.05);
    }
    CHECK(G::randn({1}).size() == 1 && !std::isnan(G::randn({3}).sum().item()));

    // element writes and to<device>
    {
        G t = G::zeros({2, 3});
        t(1, 2) = 4.f;
        t(-2, 0) = 2.f;
        const float value = t(1, 2);
        CHECK(value == 4.f && t.at({0, 0}) == 2.f);
        t.transpose(0, 1)(1, 0) = 9.f;
        CHECK(t.at({0, 1}) == 9.f);
        const G& view = t;
        CHECK(view(1, 2) == 4.f);
        G frozen = t.as_const();
        CHECK(throws([&] { frozen(0, 0) = 1.f; }));
        G leaf({1.f, 2.f}, c::autograd::requires_grad);
        CHECK(throws([&] { leaf(0) = 3.f; }));
        CHECK(throws([&] { leaf.to<host>(); }));
        CHECK(throws([&] { H({1.f}, c::autograd::requires_grad).to<cl>(); }));
        CHECK(leaf.detach().to<host>().at({1}) == 2.f);
        CHECK(t.to<cl>().shares_storage_with(t));
        const H h = t.to<host>();
        CHECK(h.at({1, 2}) == 4.f);
    }
    return test::exit_code();
}
