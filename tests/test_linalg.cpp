// solve / inv / det / svd on every backend that is compiled in, against the identities that define them
// (a x = b, a a^-1 = I, det(ab) = det a det b, u diag(s) vh = a, orthonormal u and vh) and against each other.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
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
    template<class T, class F>
    tensor<T> build(const shape_t& shape, F f) {
        std::size_t n = 1;
        for (const std::size_t d : shape) n *= d;
        std::vector<T> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(f(i));
        return tensor<T>::from_flat(shape, v);
    }

    /// `batch` matrices (none when 0) of `rows x cols`, well conditioned (a dominant diagonal).
    template<class T>
    tensor<T> matrices(std::size_t batch, std::size_t rows, std::size_t cols, double seed) {
        const shape_t shape = batch == 0 ? shape_t{rows, cols} : shape_t{batch, rows, cols};
        const std::size_t per = rows * cols;
        return build<T>(shape, [=](std::size_t i) {
            const std::size_t b = i / per, r = (i % per) / cols, col = i % cols;
            return std::sin(0.7 * static_cast<double>(r) + 1.3 * static_cast<double>(col) + 0.5 * static_cast<double>(b) + seed) +
                   (r == col ? static_cast<double>(rows) : 0.0);
        });
    }

    template<class T>
    tensor<T> identity(std::size_t batch, std::size_t n) {
        const shape_t shape = batch == 0 ? shape_t{n, n} : shape_t{batch, n, n};
        return build<T>(shape, [=](std::size_t i) { return (i % (n * n)) / n == i % n ? 1.0 : 0.0; });
    }

    bool is_near(const tensor<double>& a, const tensor<double>& b, double tol) { return test::same_values(a, b, tol); }

    /// An n x n matrix with `values` on the diagonal and zeros elsewhere.
    template<class T>
    tensor<T> diagonal_matrix(std::initializer_list<double> values) {
        const std::vector<double> d(values);
        const std::size_t n = d.size();
        return build<T>({n, n}, [&](std::size_t i) { return i / n == i % n ? d[i % n] : 0.0; });
    }

    /// True when `f` throws an `Ex` whose message contains `text`.
    template<class Ex, class F>
    bool throws_with(F&& f, const char* text) {
        try { (void)f(); }
        catch (const Ex& e) { return std::string(e.what()).find(text) != std::string::npos; }
        catch (...) { return false; }
        return false;
    }
}

template<be::selector B>
static void check_backend(be::kind expected, double tol) {
    // solve: a matrix, several right-hand sides, a vector, a batch
    const auto A = matrices<double>(0, 6, 6, 0.2);
    const auto R = build<double>({6, 3}, [](std::size_t i) { return std::cos(0.3 * static_cast<double>(i)); });
    const auto X = c::solve<B>(A, R);
    CHECK(be::last_used() == expected);
    CHECK(X.shape() == R.shape());
    CHECK(is_near(A.matmul(X), R, tol));
    CHECK(is_near(X, c::solve<be::native>(A, R), tol));
    const auto v = build<double>({6}, [](std::size_t i) { return std::sin(1.0 + static_cast<double>(i)); });
    const auto xv = c::solve<B>(A, v);
    CHECK(xv.shape() == v.shape());
    CHECK(is_near(A.matmul(xv), v, tol));
    const auto A3 = matrices<double>(3, 4, 4, 0.5);
    const auto R3 = build<double>({3, 4, 2}, [](std::size_t i) { return std::sin(0.4 * static_cast<double>(i) + 1.0); });
    const auto X3 = c::solve<B>(A3, R3);
    CHECK(is_near(A3.matmul(X3), R3, tol));
    CHECK(is_near(c::solve<B>(A.transpose(0, 1), R), c::solve<be::native>(A.transpose(0, 1), R), tol));   // strided input

    // inv
    CHECK(is_near(A.matmul(c::inv<B>(A)), identity<double>(0, 6), tol));
    CHECK(is_near(A3.matmul(c::inv<B>(A3)), identity<double>(3, 4), tol));

    // det
    const auto D = tensor<double>::from_flat({3, 3}, std::vector<double>{2, 1, 1, 1, 3, 2, 1, 0, 0});
    CHECK_VALUES(c::det<B>(D), {-1}, tol);
    const auto A2 = matrices<double>(0, 6, 6, 1.1);
    const double d1 = c::det<B>(A).item(), d2 = c::det<B>(A2).item(), d12 = c::det<B>(A.matmul(A2)).item();
    CHECK(std::abs(d12 - d1 * d2) <= 1e-8 * std::abs(d1 * d2));
    CHECK(c::det<B>(A3).shape() == shape_t{3});
    CHECK(c::det<B>(A).ndim() == 0);
    const auto singular = tensor<double>::from_flat({3, 3}, std::vector<double>{1, 2, 3, 2, 4, 6, 1, 0, 1});
    CHECK_VALUES(c::det<B>(singular), {0}, tol);

    // svd: tall, wide, square, vectors, a batch; reconstruction, orthonormality, order, values
    const std::vector<std::pair<std::size_t, std::size_t>> sizes = {{6, 4}, {4, 6}, {5, 5}, {1, 3}, {3, 1}};
    for (const auto& [m, n] : sizes) {
        const auto M = matrices<double>(0, m, n, 0.9);
        const auto r = c::svd<B>(M);
        const std::size_t k = std::min(m, n);
        CHECK(r.u.shape() == shape_t({m, k}) && r.s.shape() == shape_t({k}) && r.vh.shape() == shape_t({k, n}));
        CHECK(is_near((r.u * r.s).matmul(r.vh), M, tol));
        CHECK(is_near(r.u.transpose(0, 1).matmul(r.u), identity<double>(0, k), tol));
        CHECK(is_near(r.vh.matmul(r.vh.transpose(0, 1)), identity<double>(0, k), tol));
        const auto values = test::flat(r.s);
        for (std::size_t i = 0; i + 1 < values.size(); ++i) CHECK(values[i] >= values[i + 1]);
        CHECK(values.back() >= 0);
        CHECK(is_near(r.s, c::svd<be::native>(M).s, tol));
    }
    const auto M3 = matrices<double>(2, 5, 3, 0.4);
    const auto r3 = c::svd<B>(M3);
    CHECK(r3.u.shape() == shape_t({2, 5, 3}) && r3.s.shape() == shape_t({2, 3}) && r3.vh.shape() == shape_t({2, 3, 3}));
    CHECK(is_near((r3.u * r3.s.unsqueeze(1)).matmul(r3.vh), M3, tol));
    // rank one: the extra singular values vanish and the vectors stay orthonormal
    const auto rank1 = build<double>({4, 3}, [](std::size_t i) { return (1.0 + static_cast<double>(i / 3)) * (2.0 + static_cast<double>(i % 3)); });
    const auto rr = c::svd<B>(rank1);
    const auto rv = test::flat(rr.s);
    CHECK(rv[0] > 1 && rv[1] < 1e-8 && rv[2] < 1e-8);
    CHECK(is_near((rr.u * rr.s).matmul(rr.vh), rank1, tol));
    CHECK(is_near(rr.u.transpose(0, 1).matmul(rr.u), identity<double>(0, 3), tol));
    // the zero matrix
    const auto zero = c::svd<B>(tensor<double>::zeros({3, 3}));
    CHECK(is_near(zero.u.transpose(0, 1).matmul(zero.u), identity<double>(0, 3), tol));
    CHECK(is_near(zero.vh.matmul(zero.vh.transpose(0, 1)), identity<double>(0, 3), tol));
    CHECK_VALUES(zero.s, {0, 0, 0});

    // float
    const auto Af = matrices<float>(0, 5, 5, 0.3);
    const auto Rf = build<float>({5, 2}, [](std::size_t i) { return std::cos(0.2 * static_cast<double>(i)); });
    CHECK(test::same_values(Af.matmul(c::solve<B>(Af, Rf)), Rf, 1e-3));
    const auto rf = c::svd<B>(Af);
    CHECK(test::same_values((rf.u * rf.s).matmul(rf.vh), Af, 1e-3));
}

static void errors() {
    const auto A = matrices<double>(0, 4, 4, 0.2);
    const auto R = build<double>({4, 2}, [](std::size_t i) { return static_cast<double>(i); });
    const auto singular = tensor<double>::from_flat({3, 3}, std::vector<double>{1, 2, 3, 2, 4, 6, 1, 0, 1});
    CHECK_THROWS(c::solve(matrices<double>(0, 3, 4, 0.1), R), std::invalid_argument);        // not square
    CHECK_THROWS(c::det(matrices<double>(0, 3, 4, 0.1)), std::invalid_argument);
    CHECK_THROWS(c::inv(matrices<double>(0, 3, 4, 0.1)), std::invalid_argument);
    CHECK_THROWS(c::det(build<double>({4}, [](std::size_t i) { return static_cast<double>(i); })), std::invalid_argument);   // not a matrix
    CHECK_THROWS(c::svd(build<double>({4}, [](std::size_t i) { return static_cast<double>(i); })), std::invalid_argument);
    CHECK_THROWS(c::solve(A, build<double>({5, 2}, [](std::size_t i) { return static_cast<double>(i); })), std::invalid_argument);
    CHECK_THROWS(c::solve(A, build<double>({5}, [](std::size_t i) { return static_cast<double>(i); })), std::invalid_argument);
    CHECK_THROWS(c::solve(matrices<double>(3, 4, 4, 0.2), matrices<double>(2, 4, 2, 0.2)), std::invalid_argument);   // batch mismatch
    CHECK_THROWS(c::solve(singular, build<double>({3, 1}, [](std::size_t i) { return static_cast<double>(i); })), std::runtime_error);
    CHECK_THROWS(c::inv(singular), std::runtime_error);

    // BLAS and oneDNN have no linear algebra routines
    if constexpr (cfg::has_blas) CHECK_THROWS(c::solve<be::blas>(A, R), std::invalid_argument);
    else CHECK_THROWS(c::solve<be::blas>(A, R), std::logic_error);
    if constexpr (cfg::has_onednn) CHECK_THROWS(c::svd<be::onednn>(A), std::invalid_argument);
    else CHECK_THROWS(c::svd<be::onednn>(A), std::logic_error);
    // an accelerator that is not compiled in, or an element type it does not take
    const auto Ald = matrices<long double>(0, 4, 4, 0.2);
    const auto Rld = build<long double>({4, 1}, [](std::size_t i) { return static_cast<double>(i); });
    if constexpr (cfg::has_lapack) {
        CHECK_THROWS(c::solve<be::lapack>(Ald, Rld), std::invalid_argument);
    } else {
        CHECK_THROWS(c::solve<be::lapack>(A, R), std::logic_error);
        CHECK_THROWS(c::det<be::lapack>(A), std::logic_error);
    }
    if constexpr (cfg::has_eigen) {
        CHECK_THROWS(c::solve<be::eigen>(Ald, Rld), std::invalid_argument);
    } else {
        CHECK_THROWS(c::solve<be::eigen>(A, R), std::logic_error);
        CHECK_THROWS(c::svd<be::eigen>(A), std::logic_error);
    }
    // `automatic` and native take any fractional type
    CHECK(test::same_values(Ald.matmul(c::solve(Ald, Rld)), Rld, 1e-9));
    CHECK(be::last_used() == be::kind::native);
}

static void dispatch_rules() {
    const auto small = matrices<double>(0, 3, 3, 0.2);                 // 9 entries: below the threshold
    const auto rhs3 = build<double>({3, 1}, [](std::size_t i) { return static_cast<double>(i) + 1.0; });
    (void)c::solve(small, rhs3);
    CHECK(be::last_used() == be::kind::native);
    const auto big = matrices<double>(0, 10, 10, 0.2);                 // 100 entries
    const auto rhs10 = build<double>({10, 1}, [](std::size_t i) { return static_cast<double>(i) + 1.0; });
    const be::kind best = cfg::has_lapack ? be::kind::lapack : (cfg::has_eigen ? be::kind::eigen : be::kind::native);
    (void)c::solve(big, rhs10);
    CHECK(be::last_used() == best);
    (void)c::svd(big);
    CHECK(be::last_used() == best);
    (void)c::det(big);
    CHECK(be::last_used() == best);
    (void)c::inv(big);
    CHECK(be::last_used() == best);
    // the switches only steer `automatic`
    be::enable_lapack(false);
    (void)c::solve(big, rhs10);
    CHECK(be::last_used() == (cfg::has_eigen ? be::kind::eigen : be::kind::native));
    be::enable_eigen(false);
    (void)c::solve(big, rhs10);
    CHECK(be::last_used() == be::kind::native);
    if constexpr (cfg::has_lapack) { (void)c::solve<be::lapack>(big, rhs10); CHECK(be::last_used() == be::kind::lapack); }
    if constexpr (cfg::has_eigen) { (void)c::solve<be::eigen>(big, rhs10); CHECK(be::last_used() == be::kind::eigen); }
    be::enable_lapack(true);
    be::enable_eigen(true);
    CHECK(be::lapack_enabled() == cfg::has_lapack);
}

template<class F>
static std::vector<double> numeric_gradient(const tensor<double>& x, F f) {
    const std::vector<double> base = test::flat(x);
    std::vector<double> g(base.size());
    const double h = 1e-6;
    for (std::size_t i = 0; i < base.size(); ++i) {
        std::vector<double> plus = base, minus = base;
        plus[i] += h;
        minus[i] -= h;
        g[i] = (f(tensor<double>::from_flat(x.shape(), plus)) - f(tensor<double>::from_flat(x.shape(), minus))) / (2 * h);
    }
    return g;
}

static bool agrees(const tensor<double>& analytic, const std::vector<double>& numeric) {
    return test::close(test::flat(analytic), numeric, 1e-5);
}

static void gradients() {
    const auto A = matrices<double>(0, 3, 3, 0.3);
    const auto B = build<double>({3, 2}, [](std::size_t i) { return std::sin(1.0 + static_cast<double>(i)); });
    const auto W = build<double>({3, 2}, [](std::size_t i) { return std::cos(2.0 + static_cast<double>(i)); });
    {   // solve: both operands
        auto a = tensor<double>::from_flat(A.shape(), test::flat(A), ag::requires_grad);
        auto b = tensor<double>::from_flat(B.shape(), test::flat(B), ag::requires_grad);
        (c::solve(a, b) * W).sum().backward();
        CHECK(agrees(*a.grad(), numeric_gradient(A, [&](const tensor<double>& t) { return (c::solve(t, B) * W).sum().item(); })));
        CHECK(agrees(*b.grad(), numeric_gradient(B, [&](const tensor<double>& t) { return (c::solve(A, t) * W).sum().item(); })));
    }
    {   // solve with a vector right-hand side
        const auto v = build<double>({3}, [](std::size_t i) { return 1.0 + static_cast<double>(i); });
        const auto wv = build<double>({3}, [](std::size_t i) { return std::cos(static_cast<double>(i)); });
        auto a = tensor<double>::from_flat(A.shape(), test::flat(A), ag::requires_grad);
        auto b = tensor<double>::from_flat(v.shape(), test::flat(v), ag::requires_grad);
        (c::solve(a, b) * wv).sum().backward();
        CHECK(agrees(*a.grad(), numeric_gradient(A, [&](const tensor<double>& t) { return (c::solve(t, v) * wv).sum().item(); })));
        CHECK(agrees(*b.grad(), numeric_gradient(v, [&](const tensor<double>& t) { return (c::solve(A, t) * wv).sum().item(); })));
    }
    {   // inv
        const auto W3 = build<double>({3, 3}, [](std::size_t i) { return std::sin(0.5 + static_cast<double>(i)); });
        auto a = tensor<double>::from_flat(A.shape(), test::flat(A), ag::requires_grad);
        (c::inv(a) * W3).sum().backward();
        CHECK(agrees(*a.grad(), numeric_gradient(A, [&](const tensor<double>& t) { return (c::inv(t) * W3).sum().item(); })));
    }
    {   // det
        auto a = tensor<double>::from_flat(A.shape(), test::flat(A), ag::requires_grad);
        c::det(a).backward();
        CHECK(agrees(*a.grad(), numeric_gradient(A, [](const tensor<double>& t) { return c::det(t).item(); })));
    }
    {   // a batch: the gradient has the shape of the input
        auto a = tensor<double>::from_flat({2, 3, 3}, test::flat(matrices<double>(2, 3, 3, 0.6)), ag::requires_grad);
        c::det(a).sum().backward();
        CHECK(a.grad()->shape() == a.shape());
    }
}

// Value safety: a number that looks valid but is not must never come out. The same rules for every backend.
template<be::selector B>
static void value_safety() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // NaN / Inf in an input: an error that names the matrix of the batch holding it
    for (const double bad : {nan, inf, -inf}) {
        auto A = matrices<double>(4, 5, 5, 0.2).copy();
        A(2, 1, 2) = bad;
        const auto R = build<double>({4, 5, 2}, [](std::size_t i) { return std::cos(0.3 * static_cast<double>(i)); });
        auto Rbad = R.copy();
        Rbad(3, 0, 1) = bad;
        const auto good = matrices<double>(4, 5, 5, 0.2);
        CHECK_THROWS(c::solve<B>(A, R), std::invalid_argument);
        CHECK(throws_with<std::invalid_argument>([&] { return c::solve<B>(A, R); }, "matrix 2"));
        CHECK(throws_with<std::invalid_argument>([&] { return c::solve<B>(good, Rbad); }, "matrix 3"));
        CHECK(throws_with<std::invalid_argument>([&] { return c::inv<B>(A); }, "matrix 2"));
        CHECK(throws_with<std::invalid_argument>([&] { return c::det<B>(A); }, "matrix 2"));
        CHECK(throws_with<std::invalid_argument>([&] { return c::svd<B>(A).s; }, "matrix 2"));
    }

    // a finite input whose answer does not fit: x = 1e300 / 1e-300
    const auto tiny = build<double>({1, 1}, [](std::size_t) { return 1e-300; });
    const auto huge = build<double>({1, 1}, [](std::size_t) { return 1e300; });
    CHECK(throws_with<std::runtime_error>([&] { return c::solve<B>(tiny, huge); }, "not finite"));

    // det: out of range is an error, a product that only passes through an out-of-range value is not
    CHECK(throws_with<std::runtime_error>([&] { return c::det<B>(diagonal_matrix<double>({1e200, 1e200})); }, "overflows"));
    CHECK(throws_with<std::runtime_error>([&] { return c::det<B>(diagonal_matrix<double>({1e-200, 1e-200})); }, "underflows"));
    CHECK(throws_with<std::runtime_error>([&] { return c::det<B>(diagonal_matrix<float>({1e30, 1e30})); }, "overflows"));
    CHECK(throws_with<std::runtime_error>([&] { return c::det<B>(diagonal_matrix<float>({1e-30, 1e-30})); }, "underflows"));
    CHECK(test::same_values(c::det<B>(diagonal_matrix<double>({1e200, 1e200, 1e-200})) / 1e200, {1.0}, 1e-12));
    CHECK(test::same_values(c::det<B>(diagonal_matrix<double>({-1e-100, 1e-100, 1e100, 1e100})), {-1.0}, 1e-12));
    // an exactly zero pivot is a valid 0, not an underflow
    CHECK(test::same_values(c::det<B>(tensor<double>::zeros({3, 3})), {0.0}, 0.0));
    CHECK(test::same_values(c::det<B>(diagonal_matrix<double>({1e200, 0.0, 1e200})), {0.0}, 0.0));
    // the matrix of the batch that is out of range is named
    const auto batch = build<double>({3, 2, 2}, [](std::size_t i) {
        const std::size_t b = i / 4, r = (i % 4) / 2, col = i % 2;
        return r == col ? (b == 1 ? 1e200 : 1.0) : 0.0;
    });
    CHECK(throws_with<std::runtime_error>([&] { return c::det<B>(batch); }, "matrix 1"));
}

int main() {
    check_backend<be::native>(be::kind::native, 1e-9);
    if constexpr (cfg::has_eigen) check_backend<be::eigen>(be::kind::eigen, 1e-9);
    if constexpr (cfg::has_lapack) check_backend<be::lapack>(be::kind::lapack, 1e-9);
    // `automatic` on small matrices (big ones are in dispatch_rules)
    check_backend<be::automatic>(be::kind::native, 1e-9);            // these matrices are below the threshold
    value_safety<be::native>();
    if constexpr (cfg::has_eigen) value_safety<be::eigen>();
    if constexpr (cfg::has_lapack) value_safety<be::lapack>();
    value_safety<be::automatic>();
    errors();
    dispatch_rules();
    gradients();
    return test::exit_code();
}
