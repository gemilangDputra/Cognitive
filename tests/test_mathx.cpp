// Trigonometric / hyperbolic functions and inverses, cbrt rsqrt reciprocal sigmoid log2 log10 exp2,
// argmax / argmin, norm / length / distance: values, the three forms (free function, member, in place),
// gradients, Eigen.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "tensor_util.hpp"

using cognitive::tensor;
namespace ag = cognitive::autograd;
namespace be = cognitive::backend;
namespace cfg = cognitive::config;

namespace ref {
    using std::sin; using std::cos; using std::tan; using std::asin; using std::acos; using std::atan;
    using std::sinh; using std::cosh; using std::tanh; using std::asinh; using std::acosh; using std::atanh;
    using std::cbrt; using std::log2; using std::log10; using std::exp2;
    inline double rsqrt(double v) { return 1.0 / std::sqrt(v); }
    inline double reciprocal(double v) { return 1.0 / v; }
    inline double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
}

namespace {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> unit = {-0.9, -0.4, 0.0, 0.35, 0.8};   // inside every domain
    const std::vector<double> pos = {0.3, 1.0, 2.5, 7.0};            // positive: roots, logs, reciprocals
    const std::vector<double> ge1 = {1.5, 2.0, 4.0, 10.0};           // acosh

    template<class T> concept has_sin = requires(tensor<T> t) { t.sin(); };
    template<class T> concept has_norm = requires(tensor<T> t) { t.norm(); };
    static_assert(has_sin<double> && has_sin<float> && !has_sin<int> && has_norm<double> && !has_norm<int>);
}

// the free function, the member and the in-place form all give the reference values
#define CHECK_UNARY(NAME, INPUTS)                                                                  \
    do {                                                                                           \
        const std::vector<double>& in_ = (INPUTS);                                                  \
        std::vector<double> out_;                                                                  \
        for (double v_ : in_) out_.push_back(ref::NAME(v_));                                       \
        const auto x_ = tensor<double>::from_flat({in_.size()}, in_);                              \
        const auto want_ = tensor<double>::from_flat({out_.size()}, out_);                         \
        CHECK(test::same_values(cognitive::NAME(x_), want_, 1e-12));                               \
        CHECK(test::same_values(x_.NAME(), want_, 1e-12));                                         \
        auto y_ = x_.copy();                                                                       \
        y_.NAME##_();                                                                              \
        CHECK(test::same_values(y_, want_, 1e-12));                                                \
    } while (0)

// the gradient of sum(NAME(x)) is the derivative, the lambda
#define CHECK_GRAD(NAME, INPUTS, ...)                                                              \
    do {                                                                                           \
        const std::vector<double>& in_ = (INPUTS);                                                  \
        auto slope_ = __VA_ARGS__;                                                                 \
        std::vector<double> want_;                                                                 \
        for (double v_ : in_) want_.push_back(slope_(v_));                                         \
        auto x_ = tensor<double>::from_flat({in_.size()}, in_, ag::requires_grad);                 \
        cognitive::NAME(x_).sum().backward();                                                      \
        CHECK(test::same_values(*x_.grad(), tensor<double>::from_flat({want_.size()}, want_), 1e-10)); \
    } while (0)

// Eigen, named explicitly, against the generic loop
#define CHECK_EIGEN_UNARY(NAME, INPUTS)                                                            \
    do {                                                                                           \
        const std::vector<double>& in_ = (INPUTS);                                                  \
        const auto x_ = tensor<double>::from_flat({in_.size()}, in_);                              \
        const auto got_ = cognitive::NAME<be::eigen>(x_);                                          \
        CHECK(be::last_used() == be::kind::eigen);                                                 \
        CHECK(test::same_values(got_, cognitive::NAME<be::native>(x_), 1e-12));                    \
    } while (0)

static void unary_values() {
    CHECK_UNARY(sin, unit);   CHECK_UNARY(cos, unit);   CHECK_UNARY(tan, unit);
    CHECK_UNARY(asin, unit);  CHECK_UNARY(acos, unit);  CHECK_UNARY(atan, unit);
    CHECK_UNARY(sinh, unit);  CHECK_UNARY(cosh, unit);  CHECK_UNARY(tanh, unit);
    CHECK_UNARY(asinh, unit); CHECK_UNARY(acosh, ge1);  CHECK_UNARY(atanh, unit);
    CHECK_UNARY(cbrt, pos);   CHECK_UNARY(rsqrt, pos);  CHECK_UNARY(reciprocal, pos);
    CHECK_UNARY(sigmoid, unit);
    CHECK_UNARY(log2, pos);   CHECK_UNARY(log10, pos);  CHECK_UNARY(exp2, unit);

    // domains, extremes, other element types
    CHECK_VALUES(tensor<double>({2.0}).asin(), {qnan});
    CHECK_VALUES(tensor<double>({0.5}).acosh(), {qnan});
    CHECK_VALUES(tensor<double>({-800.0, 800.0}).sigmoid(), {0, 1});          // no overflow
    CHECK_VALUES(tensor<double>({0.0}).reciprocal(), {inf});
    CHECK_VALUES(tensor<float>({0.5f}).sigmoid(), {0.62245933}, 1e-6);
    CHECK_VALUES(tensor<float>({0.5f}).sin(), {0.47942554}, 1e-6);
    CHECK_VALUES(tensor<long double>({0.5L}).tanh(), {0.46211716}, 1e-6);
    CHECK_VALUES(cognitive::sin(tensor<double>::from_flat({2, 2}, std::vector<double>{0.1, 0.2, 0.3, 0.4}).transpose(0, 1)),
                 {std::sin(0.1), std::sin(0.3), std::sin(0.2), std::sin(0.4)});   // strided input
}

static void unary_gradients() {
    CHECK_GRAD(sin, unit, [](double x) { return std::cos(x); });
    CHECK_GRAD(cos, unit, [](double x) { return -std::sin(x); });
    CHECK_GRAD(tan, unit, [](double x) { return 1 + std::tan(x) * std::tan(x); });
    CHECK_GRAD(asin, unit, [](double x) { return 1 / std::sqrt(1 - x * x); });
    CHECK_GRAD(acos, unit, [](double x) { return -1 / std::sqrt(1 - x * x); });
    CHECK_GRAD(atan, unit, [](double x) { return 1 / (1 + x * x); });
    CHECK_GRAD(sinh, unit, [](double x) { return std::cosh(x); });
    CHECK_GRAD(cosh, unit, [](double x) { return std::sinh(x); });
    CHECK_GRAD(tanh, unit, [](double x) { return 1 - std::tanh(x) * std::tanh(x); });
    CHECK_GRAD(asinh, unit, [](double x) { return 1 / std::sqrt(x * x + 1); });
    CHECK_GRAD(acosh, ge1, [](double x) { return 1 / std::sqrt(x * x - 1); });
    CHECK_GRAD(atanh, unit, [](double x) { return 1 / (1 - x * x); });
    CHECK_GRAD(cbrt, pos, [](double x) { return 1 / (3 * std::cbrt(x) * std::cbrt(x)); });
    CHECK_GRAD(rsqrt, pos, [](double x) { return -0.5 * std::pow(x, -1.5); });
    CHECK_GRAD(reciprocal, pos, [](double x) { return -1 / (x * x); });
    CHECK_GRAD(sigmoid, unit, [](double x) { const double s = 1 / (1 + std::exp(-x)); return s * (1 - s); });
    CHECK_GRAD(log2, pos, [](double x) { return 1 / (x * std::log(2.0)); });
    CHECK_GRAD(log10, pos, [](double x) { return 1 / (x * std::log(10.0)); });
    CHECK_GRAD(exp2, unit, [](double x) { return std::exp2(x) * std::log(2.0); });
}

static void eigen_unary() {
    if constexpr (cfg::has_eigen) {
        CHECK_EIGEN_UNARY(sin, unit);   CHECK_EIGEN_UNARY(cos, unit);   CHECK_EIGEN_UNARY(tan, unit);
        CHECK_EIGEN_UNARY(asin, unit);  CHECK_EIGEN_UNARY(acos, unit);  CHECK_EIGEN_UNARY(atan, unit);
        CHECK_EIGEN_UNARY(sinh, unit);  CHECK_EIGEN_UNARY(cosh, unit);  CHECK_EIGEN_UNARY(tanh, unit);
        CHECK_EIGEN_UNARY(asinh, unit); CHECK_EIGEN_UNARY(acosh, ge1);  CHECK_EIGEN_UNARY(atanh, unit);
        CHECK_EIGEN_UNARY(rsqrt, pos);  CHECK_EIGEN_UNARY(reciprocal, pos);
        CHECK_EIGEN_UNARY(sigmoid, unit);
        CHECK_EIGEN_UNARY(log2, pos);   CHECK_EIGEN_UNARY(log10, pos);
        // no Eigen kernel for these two: the explicit form says so, `automatic` runs them natively
        const auto x = tensor<double>::from_flat({pos.size()}, pos);
        CHECK_THROWS(cognitive::cbrt<be::eigen>(x), std::invalid_argument);
        CHECK_THROWS(cognitive::exp2<be::eigen>(x), std::invalid_argument);
        CHECK_VALUES(cognitive::cbrt(x), {std::cbrt(0.3), 1, std::cbrt(2.5), std::cbrt(7.0)});
        // large tensors go to Eigen under `automatic`, and agree with the generic loop
        std::vector<double> many(20000);
        for (std::size_t i = 0; i < many.size(); ++i) many[i] = std::sin(0.01 * static_cast<double>(i));
        const auto big = tensor<double>::from_flat({many.size()}, many);
        const auto fast = cognitive::tanh(big);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(test::same_values(fast, cognitive::tanh<be::native>(big), 1e-12));
        auto in_place = big.copy();
        in_place.sigmoid_();
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(test::same_values(in_place, cognitive::sigmoid<be::native>(big), 1e-12));
    } else {
        const auto x = tensor<double>::from_flat({unit.size()}, unit);
        CHECK_THROWS(cognitive::sin<be::eigen>(x), std::logic_error);
    }
    const auto x = tensor<double>::from_flat({unit.size()}, unit);
    if constexpr (cfg::has_blas) CHECK_THROWS(cognitive::sin<be::blas>(x), std::invalid_argument);
    else CHECK_THROWS(cognitive::sin<be::blas>(x), std::logic_error);
}

static void arg_extrema() {
    const auto m = tensor<double>::from_flat({2, 3}, std::vector<double>{1, 5, 2, 7, 3, 9});
    CHECK_EQ(m.argmax().item(), 5);
    CHECK_EQ(m.argmin().item(), 0);
    CHECK(m.argmax().ndim() == 0);
    CHECK_VALUES(m.argmax(1), {1, 2});
    CHECK_VALUES(m.argmin(1), {0, 1});
    CHECK_VALUES(m.argmax(0), {1, 0, 1});
    CHECK_VALUES(m.argmax(-1), {1, 2});                                  // negative dimension
    CHECK((m.argmax(1, true).shape() == cognitive::shape_t{2, 1}));
    CHECK((m.argmax(1).shape() == cognitive::shape_t{2}));
    CHECK_EQ(m.transpose(0, 1).argmax().item(), 5);                      // flattened in logical order
    CHECK_EQ(m.transpose(0, 1).argmin().item(), 0);
    CHECK_EQ(cognitive::argmax(m).item(), 5);                            // free functions
    CHECK_VALUES(cognitive::argmin(m, 0, true), {0, 1, 0});

    CHECK_EQ(tensor<double>({3.0, 3.0, 1.0}).argmax().item(), 0);        // the first of equal elements wins
    CHECK_EQ(tensor<double>({2.0, 1.0, 1.0}).argmin().item(), 1);
    CHECK_EQ(tensor<int>::from_flat({3}, std::vector<int>{3, 9, 2}).argmax().item(), 1);                 // any ordered type
    CHECK(sizeof(m.argmax().item()) == sizeof(std::int64_t));
    CHECK_THROWS(tensor<double>::zeros({0}).argmax(), std::exception);
    CHECK_THROWS(tensor<double>::zeros({0}).argmin(), std::exception);
    CHECK_THROWS(m.argmax(2), std::exception);
}

static void norms() {
    const tensor<double> v({3.0, -4.0});
    CHECK_VALUES(v.norm(), {5});
    CHECK_VALUES(v.length(), {5});
    CHECK_VALUES(v.norm(1.0), {7});
    CHECK_VALUES(v.norm(inf), {4});
    CHECK_VALUES(v.norm(-inf), {3});
    CHECK_VALUES(v.norm(0.0), {2});
    CHECK_VALUES(v.norm(3.0), {std::cbrt(27.0 + 64.0)});
    CHECK_VALUES(cognitive::norm(v), {5});
    CHECK_VALUES(cognitive::norm(v, 1.0), {7});
    CHECK_VALUES(cognitive::length(v), {5});
    CHECK(v.norm().ndim() == 0);

    const auto m = tensor<double>::from_flat({2, 2}, std::vector<double>{3, 4, 0, 12});
    CHECK_VALUES(m.norm(), {13});
    CHECK_VALUES(m.norm(2.0, 1), {5, 12});
    CHECK_VALUES(m.norm(2.0, 0), {3, std::sqrt(160.0)});
    CHECK_VALUES(m.norm(1.0, -1), {7, 12});
    CHECK((m.norm(2.0, 1, true).shape() == cognitive::shape_t{2, 1}));
    CHECK_VALUES(m.length(0), {3, std::sqrt(160.0)});
    CHECK_VALUES(cognitive::norm(m, 2.0, 1), {5, 12});
    CHECK_VALUES(cognitive::length(m, 1), {5, 12});
    CHECK_VALUES(m.transpose(0, 1).norm(), {13});                         // strided input
    CHECK_VALUES(m.transpose(0, 1).norm(2.0, 0), {5, 12});

    const tensor<double> a({1.0, 2.0}), b({4.0, 6.0});
    CHECK_VALUES(a.distance(b), {5});
    CHECK_VALUES(a.distance(b, 1.0), {7});
    CHECK_VALUES(cognitive::distance(a, b), {5});
    CHECK_VALUES(cognitive::distance(a, b, inf), {4});
    CHECK_VALUES(m.distance(tensor<double>({3.0, 4.0}), 2.0, 1), {0, std::sqrt(73.0)});  // broadcast
    CHECK_VALUES(cognitive::distance(m, tensor<double>({3.0, 4.0}), 2.0, 1), {0, std::sqrt(73.0)});

    CHECK_VALUES(tensor<double>({1.0, qnan}).norm(), {qnan});             // NaN propagates
    CHECK_VALUES(tensor<double>({1.0, qnan}).norm(inf), {qnan});
    CHECK_VALUES(tensor<double>::zeros({0}).norm(), {0});
    CHECK_THROWS(tensor<double>::zeros({0}).norm(inf), std::exception);
    CHECK_VALUES(tensor<float>({3.0f, 4.0f}).norm(), {5});
}

static void norm_gradients() {
    const auto close = [](const tensor<double>& g, std::initializer_list<double> want) { return test::same_values(g, want, 1e-10); };
    {   // p = 2: x / norm, and 0 at the zero vector
        tensor<double> x({3.0, 4.0}, ag::requires_grad);
        x.norm().backward();
        CHECK(close(*x.grad(), {0.6, 0.8}));
        tensor<double> z({0.0, 0.0}, ag::requires_grad);
        z.norm().backward();
        CHECK(close(*z.grad(), {0, 0}));
    }
    {   // p = 1: sign(x)
        tensor<double> x({3.0, -4.0, 0.0}, ag::requires_grad);
        x.norm(1.0).backward();
        CHECK(close(*x.grad(), {1, -1, 0}));
    }
    {   // p = inf: sign(x) split between the elements that tie for the largest |x|
        tensor<double> x({2.0, -2.0, 1.0}, ag::requires_grad);
        x.norm(inf).backward();
        CHECK(close(*x.grad(), {0.5, -0.5, 0}));
        tensor<double> y({2.0, 3.0, -1.0}, ag::requires_grad);
        y.norm(-inf).backward();
        CHECK(close(*y.grad(), {0, 0, -1}));
    }
    {   // any other p: sign(x) |x|^(p-1) / norm^(p-1)
        tensor<double> x({1.0, 2.0}, ag::requires_grad);
        x.norm(3.0).backward();
        const double n = std::cbrt(9.0);
        CHECK(close(*x.grad(), {1 / (n * n), 4 / (n * n)}));
    }
    {   // along a dimension, with and without keepdim
        auto m = tensor<double>::from_flat({2, 2}, std::vector<double>{3, 4, 0, 12}, ag::requires_grad);
        m.norm(2.0, 1).sum().backward();
        CHECK(close(*m.grad(), {0.6, 0.8, 0, 1}));
        auto k = tensor<double>::from_flat({2, 2}, std::vector<double>{3, 4, 0, 12}, ag::requires_grad);
        (k.norm(2.0, 1, true) * 2.0).sum().backward();
        CHECK(close(*k.grad(), {1.2, 1.6, 0, 2}));
    }
    {   // distance: (a - b) / d for a, the opposite for b
        tensor<double> a({1.0, 2.0}, ag::requires_grad), b({4.0, 6.0}, ag::requires_grad);
        a.distance(b).backward();
        CHECK(close(*a.grad(), {-0.6, -0.8}));
        CHECK(close(*b.grad(), {0.6, 0.8}));
    }
}

int main() {
    unary_values();
    unary_gradients();
    eigen_unary();
    arg_extrema();
    norms();
    norm_gradients();
    return test::exit_code();
}
