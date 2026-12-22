// mean / max / min / dot, scalar operators, in-place operators.
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

template<class T> concept has_mul_scalar = requires(const tensor<T>& t) { t * 2; };
template<class T> concept has_sub_assign = requires(tensor<T>& t) { t -= t; };
template<class T> concept has_mean = requires(const tensor<T>& t) { t.mean(); };
template<class T> concept has_dot = requires(const tensor<T>& t) { t.dot(t); };

static bool is_near(double a, double b) { return std::fabs(a - b) < 1e-9; }

// ---- scalar operators ---------------------------------------------------------
static void scalar_operators() {
    tensor<double> a({{1, 2}, {3, 4}});
    CHECK_EQ((a + 1).at({1, 1}), 5.0);
    CHECK_EQ((1 + a).at({0, 0}), 2.0);
    CHECK_EQ((a - 1).at({0, 0}), 0.0);
    CHECK_EQ((1 - a).at({1, 1}), -3.0);
    CHECK_EQ((a * 0.5).at({1, 0}), 1.5);
    CHECK_EQ((2 * a).at({1, 1}), 8.0);
    CHECK_EQ((a / 2).at({1, 1}), 2.0);
    CHECK_EQ((12 / a).at({1, 1}), 3.0);
    CHECK((a + 1).shape() == a.shape());
    CHECK(!(a + 1).shares_storage_with(a));

    // different scalar types, views
    CHECK_EQ((a + 1.5f).at({0, 0}), 2.5);
    CHECK_EQ((a.transpose(0, 1) * 3).at({0, 1}), 9.0);
    CHECK_EQ((a(cognitive::slice{}, 1) - 1).at({1}), 3.0);

    // integer tensors: the scalar becomes an int
    tensor<int> n({1, 2, 3});
    CHECK_EQ((n * 2).at({2}), 6);
    CHECK_EQ((10 / n).at({1}), 5);
    CHECK_EQ((n - 1u).at({0}), 0);

    // strings: `+` only
    tensor<std::string> s({"a", "b"});
    CHECK_EQ((s + std::string("!")).at({1}), "b!");
    static_assert(!has_mul_scalar<std::string> && has_mul_scalar<int>);

    // a 0-d tensor (result of a reduction) is also a plain operand
    CHECK_EQ((a - a.mean()).at({1, 1}), 1.5);
    CHECK_EQ((a / a.sum()).at({1, 1}), 0.4);
}

static void scalar_gradients() {
    tensor<double> w({1.0, 2.0, 4.0}, autograd::requires_grad);
    auto y = ((w + 1) * 3 - 2) / 4;                // (3w + 1) / 4
    y.sum().backward();
    CHECK(is_near(w.grad()->at({0}), 0.75));
    CHECK(is_near(w.grad()->at({2}), 0.75));
    CHECK(y.grad_fn_name() == "Div");

    w.zero_grad();
    (2 / w).sum().backward();                       // -2 / w^2
    CHECK(is_near(w.grad()->at({0}), -2.0));
    CHECK(is_near(w.grad()->at({1}), -0.5));
    CHECK(is_near(w.grad()->at({2}), -0.125));

    w.zero_grad();
    (1 - w).sum().backward();                       // -1
    CHECK(is_near(w.grad()->at({1}), -1.0));
}

// ---- in-place operators ---------------------------------------------------------
static void inplace() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<double> a({{1, 2}, {3, 4}});
    auto alias = a.view();
    (a += 1) += 1;
    CHECK_EQ(a.at({0, 0}), 3.0);
    CHECK_EQ(alias.at({1, 1}), 6.0);               // visible through the other handle
    a -= 2;
    CHECK_EQ(a.at({0, 0}), 1.0);
    a *= 3;
    CHECK_EQ(a.at({0, 1}), 6.0);
    a /= 3;
    CHECK_EQ(a.at({1, 0}), 3.0);

    tensor<double> row({10, 20});
    a += row;                                       // broadcast on the right
    CHECK_EQ(a.at({1, 1}), 24.0);
    a -= a;                                         // same storage: copied first
    CHECK_EQ(a.at({1, 1}), 0.0);
    a += a.transpose(0, 1);                         // overlapping view of itself
    CHECK_EQ(a.at({0, 1}), 0.0);

    tensor<double> b({{1, 2}, {3, 4}});
    b.transpose(0, 1) += tensor<double>({{10, 20}, {30, 40}});   // non-contiguous target
    CHECK_EQ(b.at({0, 1}), 2.0 + 30.0);            // b(0,1) is b^T(1,0), which got 30
    CHECK_EQ(b.at({1, 0}), 3.0 + 20.0);
    b(cognitive::slice{}, 0) *= 2;                  // a column view
    CHECK_EQ(b.at({0, 0}), 22.0);

    // the right side may not grow the target
    tensor<double> small({1.0, 2.0});
    CHECK_THROWS(small += tensor<double>({{1.0, 2.0}, {3.0, 4.0}}), std::invalid_argument);
    CHECK_THROWS(small += tensor<double>({1.0, 2.0, 3.0}), std::invalid_argument);
    // const views are not writable
    const tensor<double> c({1.0, 2.0});
    auto cv = c.view();
    CHECK_THROWS(cv += 1, std::logic_error);

    tensor<int> n({4, 8});
    n /= 2;
    CHECK_EQ(n.at({1}), 4);
    CHECK_THROWS(n += 1.9, std::invalid_argument);  // a fractional scalar is not silently truncated any more
    CHECK_EQ(n.at({0}), 2);
    n += 2.0;                                       // an integral value converts without loss
    CHECK_EQ(n.at({0}), 4);
    static_assert(!has_sub_assign<std::string> && has_sub_assign<int>);
    tensor<std::string> s({"a"});
    s += std::string("b");
    CHECK_EQ(s.at({0}), "ab");

    // a leaf that requires grad can still be updated (a warning is logged)
    tensor<double> w({1.0, 2.0}, autograd::requires_grad);
    { autograd::no_grad_guard g; w -= 0.5 * tensor<double>({1.0, 1.0}); }
    CHECK_EQ(w.at({1}), 1.5);
    CHECK(w.requires_grad());
}

// ---- mean ----------------------------------------------------------------------
static void mean() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<double> a({{1, 2, 3}, {4, 5, 6}});
    CHECK_EQ(a.mean().item(), 3.5);
    CHECK(a.mean().shape() == shape_t{});
    CHECK(a.mean(0).shape() == shape_t({3}));
    CHECK_EQ(a.mean(0).at({1}), 3.5);
    CHECK_EQ(a.mean(1).at({1}), 5.0);
    CHECK_EQ(a.mean(-1).at({0}), 2.0);
    CHECK(a.mean(1, true).shape() == shape_t({2, 1}));
    CHECK_EQ(a.transpose(0, 1).mean(0).at({1}), 5.0);

    tensor<int> n({2, 4, 7});
    CHECK_EQ(n.mean().item(), 4);                   // integer division
    CHECK_THROWS(tensor<int>::zeros({0}).mean(), std::invalid_argument);
    CHECK_THROWS(tensor<int>::zeros({2, 0}).mean(1), std::invalid_argument);
    CHECK(std::isnan(tensor<double>::zeros({0}).mean().item()));
    CHECK_THROWS(a.mean(2), std::out_of_range);
    static_assert(!has_mean<std::string> && has_mean<double>);

    tensor<double> w({{1, 2}, {3, 4}}, autograd::requires_grad);
    w.mean().backward();
    CHECK_EQ(w.grad()->at({1, 0}), 0.25);
    w.zero_grad();
    (w.mean(0) * tensor<double>({1, 3})).sum().backward();
    CHECK_EQ(w.grad()->at({0, 0}), 0.5);
    CHECK_EQ(w.grad()->at({1, 1}), 1.5);
}

// ---- max / min --------------------------------------------------------------------
static void extrema() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<double> a({{3, 9, 1}, {7, 2, 8}});
    CHECK_EQ(a.max().item(), 9.0);
    CHECK_EQ(a.min().item(), 1.0);
    CHECK(a.max().shape() == shape_t{});
    CHECK_EQ(a.max(0).at({0}), 7.0);
    CHECK_EQ(a.max(0).at({1}), 9.0);
    CHECK_EQ(a.max(1).at({1}), 8.0);
    CHECK_EQ(a.min(1).at({0}), 1.0);
    CHECK_EQ(a.min(-2).at({1}), 2.0);
    CHECK(a.max(1, true).shape() == shape_t({2, 1}));
    CHECK(a.min(0).shape() == shape_t({3}));
    CHECK_EQ(a.transpose(0, 1).max(1).at({2}), 8.0);          // strided lanes
    CHECK_EQ(a(cognitive::slice{}, 1).min().item(), 2.0);

    tensor<int> n({{-5, -2}, {-9, -1}});
    CHECK_EQ(n.max().item(), -1);
    CHECK_EQ(n.min(0).at({0}), -9);

    tensor<std::string> s({"pear", "apple", "zebra"});      // only `<` is needed
    CHECK_EQ(s.max().item(), "zebra");
    CHECK_EQ(s.min().item(), "apple");

    CHECK_THROWS(tensor<double>::zeros({0}).max(), std::invalid_argument);
    CHECK_THROWS(tensor<double>::zeros({2, 0}).min(1), std::invalid_argument);
    CHECK(tensor<double>::zeros({0, 3}).max(1).shape() == shape_t({0}));   // nothing to reduce: fine
    CHECK_THROWS(a.max(2), std::out_of_range);
    CHECK_EQ(a.max(1).max().item(), 9.0);
}

static void extrema_gradients() {
    tensor<double> a({{3, 9, 1}, {7, 2, 8}}, autograd::requires_grad);
    a.max().backward();
    CHECK_EQ(a.grad()->at({0, 1}), 1.0);
    CHECK_EQ(a.grad()->at({0, 0}), 0.0);
    CHECK(is_near(a.grad()->sum().item(), 1.0));

    a.zero_grad();
    a.min().backward();
    CHECK_EQ(a.grad()->at({0, 2}), 1.0);

    a.zero_grad();
    a.max(0).sum().backward();                      // winners: 7 (row 1), 9 (row 0), 8 (row 1)
    CHECK_EQ(a.grad()->at({1, 0}), 1.0);
    CHECK_EQ(a.grad()->at({0, 1}), 1.0);
    CHECK_EQ(a.grad()->at({1, 2}), 1.0);
    CHECK_EQ(a.grad()->at({0, 0}), 0.0);

    a.zero_grad();
    (a.min(1, true) * 2.0).sum().backward();
    CHECK_EQ(a.grad()->at({0, 2}), 2.0);
    CHECK_EQ(a.grad()->at({1, 1}), 2.0);
    CHECK(is_near(a.grad()->sum().item(), 4.0));

    // ties: the full reduction shares evenly, the dim form picks the first
    tensor<double> t({5, 5, 1, 5}, autograd::requires_grad);
    t.max().backward();
    CHECK(is_near(t.grad()->at({0}), 1.0 / 3));
    CHECK(is_near(t.grad()->at({2}), 0.0));
    t.zero_grad();
    t.max(0).backward();
    CHECK_EQ(t.grad()->at({0}), 1.0);
    CHECK_EQ(t.grad()->at({1}), 0.0);
    CHECK_EQ(t.grad()->at({3}), 0.0);

    // through a transposed view and a non-contiguous gradient
    tensor<double> b({{1, 6}, {4, 2}}, autograd::requires_grad);
    b.transpose(0, 1).max(1).sum().backward();
    CHECK_EQ(b.grad()->at({0, 1}), 1.0);
    CHECK_EQ(b.grad()->at({1, 0}), 1.0);
}

// ---- dot --------------------------------------------------------------------------
static void dot() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<double> u({1, 2, 3});
    tensor<double> v({4, 5, 6});
    CHECK_EQ(u.dot(v).item(), 32.0);
    CHECK(u.dot(v).shape() == shape_t{});
    CHECK_EQ(cognitive::dot(u, v).item(), 32.0);

    tensor<double> m({{1, 2, 3}, {4, 5, 6}});
    tensor<double> k({{1, 0}, {0, 1}, {1, 1}});
    auto mk = m.dot(k);
    CHECK(mk.shape() == shape_t({2, 2}));
    CHECK_EQ(mk.at({0, 0}), 4.0);
    CHECK_EQ(mk.at({1, 1}), 11.0);
    CHECK(m.dot(u).shape() == shape_t({2}));
    CHECK_EQ(m.dot(u).at({1}), 32.0);
    CHECK(u.dot(k).shape() == shape_t({2}));
    CHECK_EQ(u.dot(k).at({0}), 4.0);
    CHECK_EQ(u.dot(m.transpose(0, 1)).at({1}), 32.0);       // a view as operand

    CHECK_EQ(tensor<double>::full({}, 2.0).dot(v).at({2}), 12.0);   // 0-d scales

    tensor<int> i1({1, 2, 3});
    CHECK_EQ(i1.dot(i1).item(), 14);

    CHECK_THROWS(u.dot(tensor<double>({1, 2})), std::invalid_argument);
    CHECK_THROWS(m.dot(m), std::invalid_argument);
    CHECK_THROWS(tensor<double>::zeros({2, 2, 2}).dot(u), std::invalid_argument);
    static_assert(!has_dot<std::string> && has_dot<double>);

    // gradients
    tensor<double> w({1, 2, 3}, autograd::requires_grad);
    w.dot(v).backward();
    CHECK_EQ(w.grad()->at({0}), 4.0);
    CHECK_EQ(w.grad()->at({2}), 6.0);
    w.zero_grad();
    w.dot(w).backward();                            // d/dw w.w = 2w
    CHECK_EQ(w.grad()->at({1}), 4.0);
}

int main() {
    scalar_operators();
    scalar_gradients();
    inplace();
    mean();
    extrema();
    extrema_gradients();
    dot();
    return test::exit_code();
}
