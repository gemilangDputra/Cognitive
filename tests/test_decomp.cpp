// cholesky / qr / lu / eig / eigh / schur / trace / rank / cond / lstsq on every compiled-in backend, against the
// identities that define them, plus errors, value safety, gradients and element types.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace ag = cognitive::autograd;
namespace be = cognitive::backend;
namespace cfg = cognitive::config;
namespace c = cognitive;

namespace {
    template<class T>
    std::vector<T> values(const tensor<T>& t) {
        const auto flat = t.copy();
        const auto read = flat.request_read();
        return std::vector<T>(read.data() + flat.offset(), read.data() + flat.offset() + flat.size());
    }

    /// Deterministic pseudo-random entries in [-1, 1].
    template<class T>
    tensor<T> noise(const shape_t& shape, unsigned seed) {
        std::size_t n = 1;
        for (const std::size_t d : shape) n *= d;
        std::vector<T> v(n);
        unsigned state = seed * 2654435761u + 1u;
        for (auto& x : v) {
            state = state * 1664525u + 1013904223u;
            x = static_cast<T>(static_cast<double>(state >> 8) / 8388608.0 - 1.0);
        }
        return tensor<T>::from_flat(shape, v);
    }

    template<class T>
    bool is_near(const tensor<T>& a, const tensor<T>& b, double tol) {
        if (a.shape() != b.shape()) return false;
        const auto x = values(a), y = values(b);
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!(std::abs(x[i] - y[i]) <= tol)) return false;
        }
        return true;
    }

    template<class T> tensor<T> mt(const tensor<T>& a) { return c::detail::transpose_last(a).copy(); }
    template<class T> tensor<T> mul(const tensor<T>& a, const tensor<T>& b) { return c::matmul<be::native>(a, b); }

    tensor<double> identity_like(const shape_t& shape) {
        auto out = tensor<double>::zeros(shape);
        const std::size_t n = shape.back(), count = out.size() / (n * n);
        auto write = out.request_write();
        for (std::size_t b = 0; b < count; ++b) {
            for (std::size_t i = 0; i < n; ++i) write.data()[b * n * n + i * n + i] = 1.0;
        }
        return out;
    }

    bool orthonormal_columns(const tensor<double>& q, double tol) {
        shape_t shape = q.shape();
        shape[shape.size() - 2] = shape.back();
        return is_near(mul(mt(q), q), identity_like(shape), tol);
    }

    /// Strictly below the `below`-th diagonal everything is zero.
    bool upper(const tensor<double>& a, std::size_t below = 0) {
        const std::size_t m = a.shape()[a.ndim() - 2], n = a.shape().back();
        const auto v = values(a);
        for (std::size_t e = 0; e < v.size(); ++e) {
            const std::size_t i = (e / n) % m, j = e % n;
            if (i > j + below && v[e] != 0.0) return false;
        }
        return true;
    }

    tensor<double> spd(const shape_t& shape, unsigned seed) {
        const auto g = noise<double>(shape, seed);
        return (mul(g, mt(g)) + identity_like(shape)).copy();
    }

    /// a v = v diag(w), with unit columns.
    bool eigenpairs(const tensor<double>& a, const c::eig_result<double>& e, double tol) {
        const std::size_t n = a.shape().back(), count = a.size() / (n * n);
        const auto A = values(a);
        const auto W = values(e.values);
        const auto V = values(e.vectors);
        for (std::size_t b = 0; b < count; ++b) {
            for (std::size_t j = 0; j < n; ++j) {
                double length = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    std::complex<double> av{};
                    for (std::size_t k = 0; k < n; ++k) av += A[b * n * n + i * n + k] * V[b * n * n + k * n + j];
                    if (std::abs(av - W[b * n + j] * V[b * n * n + i * n + j]) > tol) return false;
                    length += std::norm(V[b * n * n + i * n + j]);
                }
                if (std::abs(length - 1.0) > tol) return false;
            }
        }
        return true;
    }

    std::vector<std::complex<double>> sorted(std::vector<std::complex<double>> v) {
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return std::abs(a.real() - b.real()) > 1e-8 ? a.real() < b.real() : a.imag() < b.imag();
        });
        return v;
    }

    bool same_spectrum(const tensor<std::complex<double>>& a, const tensor<std::complex<double>>& b, double tol) {
        const auto x = sorted(values(a)), y = sorted(values(b));
        if (x.size() != y.size()) return false;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (std::abs(x[i] - y[i]) > tol) return false;
        }
        return true;
    }
}

template<be::selector B>
static void factorizations(be::kind expected) {
    const double tol = 1e-9;
    for (const shape_t& shape : {shape_t{1, 1}, shape_t{5, 5}, shape_t{7, 4}, shape_t{4, 7}, shape_t{3, 4, 4}, shape_t{20, 20}}) {
        const auto a = noise<double>(shape, 7);
        const std::size_t k = std::min(shape[shape.size() - 2], shape.back());

        const auto f = c::qr<B>(a);
        CHECK(be::last_used() == expected);
        CHECK(f.q.shape().back() == k);
        CHECK(is_near(mul(f.q, f.r), a, tol));
        CHECK(orthonormal_columns(f.q, tol));
        CHECK(upper(f.r));

        const auto g = c::lu<B>(a);
        CHECK(be::last_used() == expected);
        CHECK(is_near(mul(mul(g.p, g.l), g.u), a, tol));
        CHECK(orthonormal_columns(g.p, tol));
        CHECK(upper(g.u));
        for (const double v : values(g.l)) CHECK(std::abs(v) <= 1.0 + 1e-12);
    }
    // singular and rank-deficient inputs are valid for qr and lu
    for (const auto& a : {tensor<double>::zeros({4, 4}), tensor<double>::ones({5, 3}), tensor<double>::ones({3, 5})}) {
        const auto g = c::lu<B>(a);
        CHECK(is_near(mul(mul(g.p, g.l), g.u), a, tol));
        const auto f = c::qr<B>(a);
        CHECK(is_near(mul(f.q, f.r), a, tol));
        CHECK(orthonormal_columns(f.q, tol));
    }

    for (const shape_t& shape : {shape_t{1, 1}, shape_t{6, 6}, shape_t{3, 4, 4}, shape_t{25, 25}}) {
        const auto a = spd(shape, 3);
        const auto l = c::cholesky<B>(a);
        CHECK(be::last_used() == expected);
        CHECK(is_near(mul(l, mt(l)), a, 1e-8));
        CHECK(upper(mt(l)));
    }
    const auto indefinite = tensor<double>::from_flat({2, 2}, std::vector<double>{1, 2, 2, 1});
    CHECK_THROWS(c::cholesky<B>(indefinite), std::runtime_error);
    const auto lopsided = tensor<double>::from_flat({2, 2}, std::vector<double>{2, 1, 0, 2});
    CHECK_THROWS(c::cholesky<B>(lopsided), std::invalid_argument);
    CHECK_THROWS(c::eigh<B>(lopsided), std::invalid_argument);
}

template<be::selector B>
static void eigen_problems(be::kind expected) {
    const double tol = 1e-8;
    for (const shape_t& shape : {shape_t{1, 1}, shape_t{2, 2}, shape_t{3, 3}, shape_t{8, 8}, shape_t{3, 4, 4}, shape_t{40, 40}}) {
        const auto g = noise<double>(shape, 11);
        const auto sym = (g + mt(g)).copy();
        const auto h = c::eigh<B>(sym);
        CHECK(be::last_used() == expected);
        CHECK(orthonormal_columns(h.vectors, tol));
        const auto diag = h.values.unsqueeze(static_cast<std::ptrdiff_t>(h.values.ndim()) - 1);
        CHECK(is_near(mul((h.vectors * diag).copy(), mt(h.vectors)), sym, tol));
        const auto w = values(h.values);
        const std::size_t n = shape.back();
        for (std::size_t i = 1; i < w.size(); ++i) CHECK(i % n == 0 || w[i - 1] <= w[i]);

        const auto s = c::schur<B>(g);
        CHECK(be::last_used() == expected);
        CHECK(orthonormal_columns(s.z, tol));
        CHECK(upper(s.t, 1));
        CHECK(is_near(mul(mul(s.z, s.t), mt(s.z)), g, tol));

        const auto e = c::eig<B>(g);
        CHECK(be::last_used() == expected);
        CHECK(eigenpairs(g, e, tol));
        CHECK(same_spectrum(e.values, c::eigvals<be::native>(g), 1e-7));
    }

    // matrices that are hard for QR iterations: a rotation, a cyclic permutation, repeated and defective values
    const auto rotation = tensor<double>::from_flat({2, 2}, std::vector<double>{0, -1, 1, 0});
    CHECK(eigenpairs(rotation, c::eig<B>(rotation), tol));
    const auto cycle = tensor<double>::from_flat({4, 4}, std::vector<double>{0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0});
    CHECK(eigenpairs(cycle, c::eig<B>(cycle), tol));
    const auto jordan = tensor<double>::from_flat({3, 3}, std::vector<double>{2, 1, 0, 0, 2, 1, 0, 0, 2});
    CHECK(eigenpairs(jordan, c::eig<B>(jordan), 1e-6));
    // Eigen's own EigenSolver returns a wrong eigenvector for this one
    const auto defective = tensor<double>::from_flat({3, 3}, std::vector<double>{1, 1, 0, -1, -1, 0, 1, 0, -1});
    CHECK(eigenpairs(defective, c::eig<B>(defective), 1e-6));
    for (const auto& a : {tensor<double>::zeros({5, 5}), tensor<double>::ones({5, 5}), tensor<double>::eye(5, 5)}) {
        CHECK(eigenpairs(a, c::eig<B>(a), tol));
    }
    // large entries do not overflow
    const auto big = (noise<double>({6, 6}, 5) * 1e200).copy();
    const auto s = c::schur<B>(big);
    CHECK(is_near((mul(mul(s.z, s.t), mt(s.z)) / 1e200).copy(), (big / 1e200).copy(), tol));
}

template<be::selector B>
static void properties_and_lstsq() {
    const double tol = 1e-9;
    const auto a = tensor<double>::from_flat({3, 3}, std::vector<double>{1, 2, 3, 2, 4, 6, 1, 0, 1});
    CHECK_EQ(c::trace(a).item(), 6.0);
    CHECK_EQ(c::rank<B>(a).item(), 2);
    CHECK_EQ(c::rank<B>(tensor<double>::zeros({3, 4})).item(), 0);
    CHECK_EQ(c::rank<B>(tensor<double>::eye(4, 4), 2.0).item(), 0);
    const auto d = tensor<double>::from_flat({2, 2}, std::vector<double>{10, 0, 0, 2});
    CHECK(std::abs(c::cond<B>(d).item() - 5.0) < tol);
    CHECK(std::isinf(c::cond<B>(tensor<double>::zeros({3, 3})).item()));

    for (const shape_t& shape : {shape_t{9, 4}, shape_t{4, 9}, shape_t{6, 6}, shape_t{2, 7, 3}}) {
        const auto m = noise<double>(shape, 17);
        shape_t rhs_shape = shape;
        rhs_shape.back() = 2;
        const auto b = noise<double>(rhs_shape, 18);
        const auto f = c::lstsq<B>(m, b);
        const auto error = (b - mul(m, f.solution)).copy();
        const auto normal = mul(mt(m), error);                        // the residual is orthogonal to range(a)
        CHECK(is_near(normal, tensor<double>::zeros(normal.shape()), 1e-8));
        for (const auto r : values(f.rank)) CHECK_EQ(r, static_cast<std::int64_t>(std::min(shape[shape.size() - 2], shape.back())));
        double total = 0, reported = 0;
        for (const double e : values(error)) total += e * e;
        for (const double e : values(f.residuals)) reported += e;
        CHECK(std::abs(total - reported) < tol);
    }
    // rank deficient: the minimum-norm solution
    const auto ones = tensor<double>::ones({3, 2});
    const auto f = c::lstsq<B>(ones, tensor<double>::from_flat({3}, std::vector<double>{2, 2, 2}));
    CHECK(f.solution.shape() == shape_t{2});
    CHECK(is_near(f.solution, tensor<double>::ones({2}), tol));
    CHECK_EQ(f.rank.item(), 1);
}

static void errors_and_types() {
    const auto rect = tensor<double>::ones({2, 3});
    CHECK_THROWS(c::cholesky(rect), std::invalid_argument);
    CHECK_THROWS(c::eig(rect), std::invalid_argument);
    CHECK_THROWS(c::eigh(rect), std::invalid_argument);
    CHECK_THROWS(c::schur(rect), std::invalid_argument);
    CHECK_THROWS(c::qr(tensor<double>::ones({3})), std::invalid_argument);
    CHECK_THROWS(c::lstsq(rect, tensor<double>::ones({3})), std::invalid_argument);
    CHECK_THROWS(c::cond(tensor<double>::zeros({0, 0})), std::invalid_argument);
    CHECK_THROWS(c::qr<be::blas>(rect), std::exception);
    const auto bad = (tensor<double>::ones({2, 2}) * std::numeric_limits<double>::quiet_NaN()).copy();
    CHECK_THROWS(c::cholesky(bad), std::invalid_argument);
    CHECK_THROWS(c::qr(bad), std::invalid_argument);
    CHECK_THROWS(c::lu(bad), std::invalid_argument);
    CHECK_THROWS(c::eig(bad), std::invalid_argument);
    CHECK_THROWS(c::eigh(bad), std::invalid_argument);
    CHECK_THROWS(c::schur(bad), std::invalid_argument);
    CHECK_THROWS(c::rank(bad), std::invalid_argument);
    CHECK_THROWS(c::lstsq(tensor<double>::eye(2, 2), bad), std::invalid_argument);

    // empty inputs
    CHECK(c::qr(tensor<double>::zeros({0, 3})).r.shape() == (shape_t{0, 3}));
    CHECK(c::eig(tensor<double>::zeros({0, 0})).values.shape() == shape_t{0});

    // float, and a transposed (strided) input
    const auto f = noise<float>({12, 12}, 2);
    const auto s = c::schur(f);
    CHECK(is_near(mul(mul(s.z, s.t), mt(s.z)), f, 1e-4));
    const auto e = c::eig(f);
    CHECK(e.values.size() == 12);
    const auto t = c::lu(f.transpose(0, 1));
    CHECK(is_near(mul(mul(t.p, t.l), t.u), mt(f), 1e-5));
    // integers have a trace
    CHECK_EQ(tensor<int>::ones({3, 3}).trace().item(), 3);
}

/// d(sum(w * f(x))) / dx against central differences; `f` sees `x` through `through` (to stay symmetric).
template<class F, class Through>
static void check_gradient(const tensor<double>& start, F f, Through through) {
    auto x = start.copy();
    x.set_requires_grad(true);
    auto out = f(through(x));
    const auto weight = noise<double>(out.shape(), 99);
    (out * weight).sum().backward();
    const auto grad = values(*x.grad());
    const auto base = values(start);
    for (std::size_t i = 0; i < base.size(); ++i) {
        const auto value = [&](double step) {
            auto v = base;
            v[i] += step;
            const ag::no_grad_guard off;
            return (f(through(tensor<double>::from_flat(start.shape(), v))) * weight).sum().item();
        };
        const double numeric = (value(1e-6) - value(-1e-6)) / 2e-6;
        CHECK(std::abs(numeric - grad[i]) < 1e-5 * (1.0 + std::abs(numeric)));
    }
}

static void gradients() {
    const auto plain = [](const tensor<double>& x) { return x; };
    const auto symmetric = [](const tensor<double>& x) { return (x + c::detail::transpose_last(x)) * 0.5; };
    const auto positive = [&](const tensor<double>& x) {
        return x.matmul(c::detail::transpose_last(x)) + identity_like(x.shape());
    };
    check_gradient(noise<double>({3, 4}, 1), [](const auto& x) { return c::trace(x); }, plain);
    check_gradient(noise<double>({2, 3, 3}, 1), [](const auto& x) { return c::trace(x); }, plain);
    check_gradient(noise<double>({4, 4}, 4), [](const auto& x) { return c::eigvalsh(x); }, symmetric);
    check_gradient(noise<double>({2, 3, 3}, 4), [](const auto& x) { return c::eigvalsh(x); }, symmetric);
    check_gradient(noise<double>({4, 4}, 6), [](const auto& x) { return c::cholesky(x); }, positive);
    check_gradient(noise<double>({2, 3, 3}, 6), [](const auto& x) { return c::cholesky(x); }, positive);
    for (const shape_t& shape : {shape_t{5, 3}, shape_t{3, 5}, shape_t{2, 4, 3}}) {
        shape_t rhs = shape;
        rhs.back() = 2;
        const auto a = noise<double>(shape, 21);
        const auto b = noise<double>(rhs, 22);
        check_gradient(a, [&](const auto& x) { return c::lstsq(x, b).solution; }, plain);
        check_gradient(b, [&](const auto& x) { return c::lstsq(a, x).solution; }, plain);
    }
    check_gradient(noise<double>({5}, 23), [](const auto& x) { return c::lstsq(noise<double>({5, 3}, 24), x).solution; }, plain);

    auto deficient = tensor<double>::ones({3, 2}).copy();
    deficient.set_requires_grad(true);
    auto out = c::lstsq(deficient, tensor<double>::ones({3, 1})).solution.sum();
    CHECK_THROWS(out.backward(), std::runtime_error);
}

int main() {
    factorizations<be::native>(be::kind::native);
    eigen_problems<be::native>(be::kind::native);
    properties_and_lstsq<be::native>();
    if constexpr (cfg::has_eigen) {
        factorizations<be::eigen>(be::kind::eigen);
        eigen_problems<be::eigen>(be::kind::eigen);
        properties_and_lstsq<be::eigen>();
    }
    if constexpr (cfg::has_lapack) {
        factorizations<be::lapack>(be::kind::lapack);
        eigen_problems<be::lapack>(be::kind::lapack);
        properties_and_lstsq<be::lapack>();
    }
    properties_and_lstsq<be::automatic>();
    errors_and_types();
    gradients();
    return test::exit_code();
}
