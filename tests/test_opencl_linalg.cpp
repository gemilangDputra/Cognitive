// Linear algebra of the OpenCL tensor, checked against the CPU tensor: values, shapes, batches, views,
// errors and gradients. Skips when there is no device.
#include <cognitive/cognitive.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "check.hpp"
namespace c = cognitive;
constexpr auto cl = c::device::kind::opencl;
constexpr auto host = c::device::kind::cpu;

template<class T, c::device::kind D>
bool same(const c::tensor<T, D>& got, const c::tensor<T>& want, double tolerance) {
    const c::tensor<T> a = got.template to<host>();
    if (a.shape() != want.shape()) return false;
    const auto x = a.copy().flatten();
    const auto y = want.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double u = static_cast<double>(x.at({i})), v = static_cast<double>(y.at({i}));
        if (!(std::abs(u - v) <= tolerance * (1.0 + std::abs(v)))) return false;
    }
    return true;
}
template<class F> bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

/// Columns of `q` (last two dimensions) are orthonormal.
template<class T>
bool orthonormal(const c::tensor<T, cl>& q, double tolerance) {
    const c::tensor<T> h = q.template to<host>().copy();
    const auto nd = static_cast<std::ptrdiff_t>(h.ndim());
    const c::tensor<T> gram = h.transpose(nd - 2, nd - 1).matmul(h);
    c::tensor<T> one = c::tensor<T>::zeros(gram.shape());
    one = one + c::tensor<T>::eye(gram.shape().back());
    return same(gram, one, tolerance);
}

/// A well-conditioned matrix: random plus a dominant diagonal.
template<class T>
c::tensor<T> square(c::shape_t shape) {
    const std::size_t n = shape.back();
    return c::tensor<T>::rand(shape, T(-1), T(1)) + c::tensor<T>::eye(n) * static_cast<T>(n / 2 + 2);
}
template<class T>
c::tensor<T> positive(c::shape_t shape) {
    const auto a = square<T>(shape);
    const auto nd = static_cast<std::ptrdiff_t>(a.ndim());
    const c::tensor<T> p = a.matmul(a.transpose(nd - 2, nd - 1));
    return (p + p.transpose(nd - 2, nd - 1)) * T(0.5);
}

template<class T>
void values(double tol) {
    using G = c::tensor<T, cl>;
    using H = c::tensor<T>;

    // square operations: single, batch, two batch dimensions, 1 x 1, odd and larger sizes
    for (const c::shape_t& s : {c::shape_t{1, 1}, {2, 2}, {5, 5}, {3, 7, 7}, {2, 3, 4, 4}, {33, 33}, {96, 96}}) {
        const H a = square<T>(s);
        const G g = a.template to<cl>();
        c::shape_t bs = s;
        bs.back() = 3;
        const H b = H::rand(bs, T(-1), T(1));
        CHECK(same(g.solve(b.template to<cl>()), a.solve(b), tol));
        CHECK(same(g.inv(), a.inv(), tol));
        if (s.back() <= 7) CHECK(same(g.det(), a.det(), tol));
        CHECK(same(g.trace(), a.trace(), tol));
        const H spd = positive<T>(s);
        CHECK(same(spd.template to<cl>().cholesky(), spd.cholesky(), tol));
    }

    // pivoting is needed, and a transposed (column-major) operand
    {
        const H a({{T(0), T(2), T(1)}, {T(1), T(1), T(0)}, {T(3), T(0), T(1)}});
        const G g = a.template to<cl>();
        const H b({T(1), T(2), T(3)});
        CHECK(same(g.solve(b.template to<cl>()), a.solve(b), tol));
        CHECK(same(g.det(), a.det(), tol));
        CHECK(same(g.transpose(0, 1).inv(), a.transpose(0, 1).copy().inv(), tol));
        const auto f = g.lu();
        const auto e = a.lu();
        CHECK(same(f.p, e.p, tol) && same(f.l, e.l, tol) && same(f.u, e.u, tol));
    }

    // qr, lu, svd of rectangular matrices and batches
    for (const c::shape_t& s : {c::shape_t{6, 4}, {4, 6}, {5, 5}, {3, 8, 3}, {2, 3, 7}, {40, 17}, {1, 5}, {5, 1}}) {
        const H a = H::rand(s, T(-1), T(1));
        const G g = a.template to<cl>();
        const auto qr = g.qr();
        CHECK(same(qr.q.matmul(qr.r), a, tol));
        CHECK(orthonormal(qr.q, tol));
        const auto qr_cpu = a.qr();
        CHECK(same(qr.r, qr_cpu.r, tol));                    // the same reflectors, so the same signs
        CHECK(same(qr.q, qr_cpu.q, tol));
        const auto lu = g.lu();
        const auto lu_cpu = a.lu();
        CHECK(same(lu.p, lu_cpu.p, tol) && same(lu.l, lu_cpu.l, tol) && same(lu.u, lu_cpu.u, tol));
        const auto f = g.svd();
        const auto e = a.svd();
        CHECK(same(f.s, e.s, tol));
        CHECK(same((f.u * f.s.unsqueeze(static_cast<std::ptrdiff_t>(f.s.ndim()) - 1)).matmul(f.vh), a, tol));
        CHECK(orthonormal(f.u, tol));
        const auto nd = static_cast<std::ptrdiff_t>(f.vh.ndim());
        CHECK(orthonormal(f.vh.transpose(nd - 2, nd - 1), tol));
        const H b = H::rand([&] { c::shape_t bs = s; bs.back() = 2; return bs; }(), T(-1), T(1));
        const auto ls = g.lstsq(b.template to<cl>());
        const auto ls_cpu = a.lstsq(b);
        CHECK(same(ls.solution, ls_cpu.solution, tol * 10));
        CHECK(same(ls.residuals, ls_cpu.residuals, tol * 10));
        CHECK(same(ls.singular_values, ls_cpu.singular_values, tol));
        CHECK(same(g.cond(), a.cond(), tol * 10));
        CHECK(ls.rank.template to<host>().copy().flatten().at({0}) == ls_cpu.rank.copy().flatten().at({0}));
    }

    // rank deficient and zero matrices: u is still completed to orthonormal columns
    {
        const H a({{T(1), T(2), T(3)}, {T(2), T(4), T(6)}, {T(1), T(0), T(1)}, {T(0), T(0), T(0)}});
        const G g = a.template to<cl>();
        CHECK(g.rank().item() == 2);
        const auto f = g.svd();
        CHECK(orthonormal(f.u, tol));
        CHECK(same((f.u * f.s.unsqueeze(0)).matmul(f.vh), a, tol));
        const auto z = G::zeros({3, 2}).svd();
        CHECK(orthonormal(z.u, tol));
        CHECK(z.s.max().item() == T{});
        CHECK(G::zeros({3, 3}).det().item() == T{});
        CHECK(G::zeros({3, 3}).eigh().values.max().item() == T{});
        const auto lu = G::zeros({3, 3}).lu();
        CHECK(same(lu.p.matmul(lu.l).matmul(lu.u), H::zeros({3, 3}), tol));
    }

    // eigh: values as on the CPU, vectors satisfy a v = v diag(w) (their signs are free)
    for (const c::shape_t& s : {c::shape_t{1, 1}, {4, 4}, {3, 5, 5}, {24, 24}}) {
        const H r = H::rand(s, T(-1), T(1));
        const auto nd = static_cast<std::ptrdiff_t>(r.ndim());
        const H a = (r + r.transpose(nd - 2, nd - 1)) * T(0.5);
        const G g = a.template to<cl>();
        const auto f = g.eigh();
        CHECK(same(f.values, a.eigh().values, tol));
        CHECK(orthonormal(f.vectors, tol));
        CHECK(same(g.matmul(f.vectors), a.matmul(f.vectors.template to<host>()), tol));
        CHECK(same(f.vectors * f.values.unsqueeze(nd - 2), a.matmul(f.vectors.template to<host>()), tol));
        CHECK(same(g.eigvalsh(), a.eigvalsh(), tol));
    }
}

/// `loss(a, b)` gives the same gradients on both devices.
template<class T, class F>
bool gradients(const c::tensor<T>& a, const c::tensor<T>& b, F loss, double tol) {
    c::tensor<T> x = a.copy(), y = b.copy();
    x.set_requires_grad(true);
    y.set_requires_grad(true);
    loss(x, y).backward();
    auto gx = a.template to<cl>().copy(), gy = b.template to<cl>().copy();
    gx.set_requires_grad(true);
    gy.set_requires_grad(true);
    loss(gx, gy).backward();
    const auto equal = [&](const auto& got, const auto& want) {
        if (!want) return !got.has_value();
        return got.has_value() && same(*got, want->copy(), tol);
    };
    return equal(gx.grad(), x.grad()) && equal(gy.grad(), y.grad());
}

template<class T>
void gradient_checks(double tol) {
    using H = c::tensor<T>;
    for (const c::shape_t& s : {c::shape_t{4, 4}, {2, 3, 3}}) {
        const H a = square<T>(s);
        c::shape_t bs = s;
        bs.back() = 2;
        const H b = H::rand(bs, T(-1), T(1));
        CHECK(gradients(a, b, [](auto& x, auto& y) { return x.solve(y).square().sum(); }, tol));
        CHECK(gradients(a, b, [](auto& x, auto& y) { return x.inv().square().sum() + y.sum(); }, tol));
        CHECK(gradients(a * static_cast<T>(0.25), b, [](auto& x, auto& y) { return x.det().sum() + y.sum(); }, tol));
        CHECK(gradients(a, b, [](auto& x, auto& y) { return x.trace().square().sum() + y.sum(); }, tol));
        CHECK(gradients(positive<T>(s), b, [](auto& x, auto& y) { return x.cholesky().square().sum() + x.cholesky().sum() + y.sum(); }, tol));
        CHECK(gradients(positive<T>(s), b, [](auto& x, auto& y) { return x.eigvalsh().square().sum() + y.sum(); }, tol));
    }
    CHECK(gradients(square<T>({3, 3}), H::rand({3}, T(-1), T(1)),
                    [](auto& x, auto& y) { return x.solve(y).sum(); }, tol));
    CHECK(gradients(H::rand({5, 3}, T(-1), T(1)), H::rand({5, 2}, T(-1), T(1)),
                    [](auto& x, auto& y) { return x.lstsq(y).solution.square().sum(); }, tol * 10));
    CHECK(gradients(H::rand({5, 3}, T(-1), T(1)), H::rand({5}, T(-1), T(1)),
                    [](auto& x, auto& y) { return x.lstsq(y).solution.sum(); }, tol * 10));
}

void errors() {
    using G = c::tensor<float, cl>;
    const G singular({{1.f, 2.f}, {2.f, 4.f}}), rect = G::ones({2, 3}), spd({{2.f, 1.f}, {1.f, 2.f}});
    CHECK(throws([&] { singular.inv(); }));
    CHECK(throws([&] { singular.solve(G({1.f, 2.f})); }));
    CHECK(singular.det().item() == 0.f);
    CHECK(throws([&] { rect.inv(); }));
    CHECK(throws([&] { rect.det(); }));
    CHECK(throws([&] { rect.cholesky(); }));
    CHECK(throws([&] { rect.eigh(); }));
    CHECK(throws([&] { spd.solve(G::ones({3})); }));
    CHECK(throws([&] { G::ones({3}).qr(); }));
    CHECK(throws([&] { singular.cholesky(); }));                        // not positive definite
    CHECK(throws([&] { G({{1.f, 2.f}, {0.f, 1.f}}).cholesky(); }));     // not symmetric
    CHECK(throws([&] { G({{1.f, 2.f}, {0.f, 1.f}}).eigh(); }));
    const G bad({{std::numeric_limits<float>::quiet_NaN(), 0.f}, {0.f, 1.f}});
    const G inf({{std::numeric_limits<float>::infinity(), 0.f}, {0.f, 1.f}});
    for (const G* m : {&bad, &inf}) {
        CHECK(throws([&] { m->inv(); }));
        CHECK(throws([&] { m->det(); }));
        CHECK(throws([&] { m->qr(); }));
        CHECK(throws([&] { m->lu(); }));
        CHECK(throws([&] { m->svd(); }));
        CHECK(throws([&] { m->eigh(); }));
        CHECK(throws([&] { m->cholesky(); }));
        CHECK(throws([&] { spd.solve(*m); }));
        CHECK(throws([&] { spd.lstsq(*m); }));
    }
    CHECK(throws([&] { (G::eye(3) * 1e20f).det(); }));                  // overflow
    CHECK(throws([&] { (G::eye(3) * 1e-20f).det(); }));                 // underflow
    CHECK(throws([&] { (G::eye(2) * 1e-30f).solve(G({1e30f, 1.f})); }));   // result not finite
    const auto other = c::device::opencl::context::create();
    CHECK(throws([&] { spd.solve(G::empty_on(other, {2})); }));

    // empty batches and matrices
    CHECK(G::zeros({0, 0}).inv().size() == 0);
    CHECK((G::zeros({0, 3, 3}).det().shape() == c::shape_t{0}));
    CHECK(G::zeros({0, 0}).det().item() == 1.f);
    CHECK((G::zeros({3, 0}).qr().q.shape() == c::shape_t{3, 0}));
    CHECK((G::zeros({0, 3}).svd().vh.shape() == c::shape_t{0, 3}));
    CHECK((G::zeros({2, 0, 4}).lu().u.shape() == c::shape_t{2, 0, 4}));

    // no graph from the decompositions that have none on the CPU; a backend is accepted
    G w({{2.f, 1.f}, {1.f, 2.f}});
    w.set_requires_grad(true);
    CHECK(!w.qr().q.requires_grad() && !w.lu().u.requires_grad() && !w.svd().u.requires_grad());
    CHECK(!w.eigh().vectors.requires_grad());
    CHECK(w.cholesky().requires_grad() && w.eigvalsh().requires_grad() && w.det().requires_grad());
    CHECK(same(c::solve<c::backend::native>(spd, G({3.f, 3.f})), c::tensor<float>({1.f, 1.f}), 1e-5));
}

/// eig / eigvals / schur: signs and order may differ from the CPU, so the defining identities are checked.
template<class T>
void schur_and_eig(double tolerance) {
    using G = c::tensor<T, cl>;
    for (const std::size_t n : {1u, 2u, 3u, 5u, 12u}) {
        const c::tensor<T> a = c::tensor<T>::rand({2, n, n}, T(-1), T(1));
        const G g = a.template to<cl>();
        const auto [t, z] = g.schur();
        CHECK(same(z.matmul(t).matmul(z.transpose(1, 2)), a, tolerance));
        CHECK(orthonormal(z, tolerance));
        const auto e = g.eig();
        const auto w = c::eigvals(g);
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t j = 0; j < n; ++j) {
                CHECK(std::abs(w.at({b, j}) - e.values.at({b, j})) <= tolerance);
                for (std::size_t i = 0; i < n; ++i) {
                    std::complex<T> left{};
                    for (std::size_t p = 0; p < n; ++p) left += a.at({b, i, p}) * e.vectors.at({b, p, j});
                    CHECK(std::abs(left - e.values.at({b, j}) * e.vectors.at({b, i, j})) <= tolerance);
                }
            }
        }
    }
    CHECK(G::zeros({0, 0}).schur().t.size() == 0);
    CHECK(throws([&] { G::zeros({2, 3}).eig(); }));
    CHECK(throws([&] { G({{std::numeric_limits<T>::quiet_NaN(), T{}}, {T{}, T{1}}}).schur(); }));
}

int main() {
    const auto devices = c::device::opencl::devices();
    if (devices.empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    c::random::seed(7);
    values<float>(2e-3);
    schur_and_eig<float>(2e-3);
    gradient_checks<float>(2e-2);
    errors();
    if (c::device::opencl::default_context()->device().extensions.find("cl_khr_fp64") != std::string::npos) {
        values<double>(1e-9);
        schur_and_eig<double>(1e-9);
        gradient_checks<double>(1e-8);
    }
    return test::exit_code();
}
