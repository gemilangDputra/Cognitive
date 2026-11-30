// abs / sign / square / sqrt / exp / log / rounding, maximum / minimum, clamp, in-place math, free functions.
#include <limits>
#include <string>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;
namespace be = cognitive::backend;

static constexpr double qnan = std::numeric_limits<double>::quiet_NaN();

template<class T> concept has_abs = requires(tensor<T> t) { t.abs(); };
template<class T> concept has_sqrt = requires(tensor<T> t) { t.sqrt(); };
template<class T> concept has_maximum = requires(tensor<T> t) { t.maximum(t); };

static void unary() {
    tensor<double> a({{-1.5, 2.0}, {0.0, 3.25}});
    CHECK_VALUES(a.abs(), {1.5, 2, 0, 3.25});
    CHECK_VALUES(cognitive::abs(a), {1.5, 2, 0, 3.25});
    CHECK_VALUES(a.sign(), {-1, 1, 0, 1});
    CHECK_VALUES(a.square(), {2.25, 4, 0, 10.5625});
    CHECK_VALUES(cognitive::abs(a).sqrt(), {std::sqrt(1.5), std::sqrt(2.0), 0, 1.8027756377319946});
    CHECK_VALUES(tensor<double>({0.0, 1.0}).exp(), {1, std::exp(1.0)});
    CHECK_VALUES(tensor<double>({1.0, std::exp(2.0)}).log(), {0, 2});
    CHECK_VALUES(cognitive::ln(tensor<double>({1.0, std::exp(2.0)})), {0, 2});
    tensor<double> r({-1.5, -0.5, 0.5, 1.5, 2.5, 2.4});
    CHECK_VALUES(r.floor(), {-2, -1, 0, 1, 2, 2});
    CHECK_VALUES(r.ceil(), {-1, -0, 1, 2, 3, 3});
    CHECK_VALUES(r.trunc(), {-1, -0, 0, 1, 2, 2});
    CHECK_VALUES(r.round(), {-2, -0, 0, 2, 2, 2});                     // half to even
    CHECK(a.abs().shape() == a.shape());
    CHECK_VALUES(a.transpose(0, 1).abs(), {1.5, 0, 2, 3.25});          // strided input

    // integers: abs / sign / square exist, sqrt does not
    tensor<int> i({-3, 4, 0});
    CHECK_VALUES(i.abs(), {3, 4, 0});
    CHECK_VALUES(i.sign(), {-1, 1, 0});
    CHECK_VALUES(i.square(), {9, 16, 0});
    static_assert(has_abs<int> && !has_sqrt<int>);
    static_assert(!has_abs<std::string> && has_maximum<std::string>);   // maximum only needs `<`

    // gradients
    tensor<double> x({-2.0, 3.0}, autograd::requires_grad);
    x.abs().sum().backward();
    CHECK_VALUES(*x.grad(), {-1, 1});
    tensor<double> y({4.0, 9.0}, autograd::requires_grad);
    y.sqrt().sum().backward();
    CHECK_VALUES(*y.grad(), {0.25, 1.0 / 6});
    tensor<double> z({1.0, 2.0}, autograd::requires_grad);
    (z.square() + z.exp() + cognitive::ln(z)).sum().backward();
    CHECK_VALUES(*z.grad(), {2 + std::exp(1.0) + 1, 4 + std::exp(2.0) + 0.5});
    tensor<double> f({1.5}, autograd::requires_grad);
    f.floor().sum().backward();
    CHECK_VALUES(*f.grad(), {0});
}

static void pairwise() {
    tensor<double> a({{-1.5, 2.0}, {0.0, 3.25}});
    tensor<double> b({0.0, 2.5});
    CHECK_VALUES(cognitive::maximum(a, b), {0, 2.5, 0, 3.25});
    CHECK_VALUES(cognitive::minimum(a, b), {-1.5, 2, 0, 2.5});
    CHECK_VALUES(a.maximum(0.0), {0, 2, 0, 3.25});                      // relu
    CHECK_VALUES(cognitive::minimum(1.0, a), {-1.5, 1, 0, 1});
    CHECK_VALUES(a.maximum(b), {0, 2.5, 0, 3.25});
    CHECK(cognitive::maximum(a, b).shape() == a.shape());
    CHECK_THROWS(cognitive::maximum(a, tensor<double>({1.0, 2.0, 3.0})), std::invalid_argument);
    CHECK_VALUES(cognitive::maximum(tensor<double>({qnan, 1.0}), tensor<double>({0.0, qnan})), {qnan, qnan});
    CHECK_VALUES(cognitive::minimum(tensor<double>({qnan, 1.0}), tensor<double>({0.0, qnan})), {qnan, qnan});
    CHECK_VALUES(cognitive::maximum(tensor<int>({1, 5}), tensor<int>({3, 2})), {3, 5});

    tensor<double> x({1.0, 2.0}, autograd::requires_grad), y({2.0, 2.0}, autograd::requires_grad);
    cognitive::maximum(x, y).sum().backward();
    CHECK_VALUES(*x.grad(), {0, 0.5});                                  // x wins nowhere / ties split
    CHECK_VALUES(*y.grad(), {1, 0.5});
    tensor<double> p({1.0, 2.0}, autograd::requires_grad);
    cognitive::minimum(p, tensor<double>({0.0})).sum().backward();      // broadcast operand
    CHECK_VALUES(*p.grad(), {0, 0});
}

static void clamping() {
    tensor<double> a({-2.0, 0.0, 0.5, 1.0, 3.0});
    CHECK_VALUES(a.clamp(0.0, 1.0), {0, 0, 0.5, 1, 1});
    CHECK_VALUES(cognitive::clamp(a, 0.0, 1.0), {0, 0, 0.5, 1, 1});
    CHECK_VALUES(a.clamp_min(0.0), {0, 0, 0.5, 1, 3});
    CHECK_VALUES(a.clamp_max(0.5), {-2, 0, 0.5, 0.5, 0.5});
    CHECK_VALUES(a.clamp(2.0, 1.0), {1, 1, 1, 1, 1});                   // lo > hi: hi wins (numpy clip)
    CHECK_VALUES(cognitive::clamp(a, tensor<double>({0.0}), tensor<double>({0.8})), {0, 0, 0.5, 0.8, 0.8});
    CHECK_VALUES(tensor<int>({-5, 5, 50}).clamp(0, 10), {0, 5, 10});
    CHECK_VALUES(tensor<float>({-1.f, 2.f}).clamp(0, 1), {0, 1});       // bounds convert to T

    tensor<double> x({-2.0, 0.0, 0.5, 1.0, 3.0}, autograd::requires_grad);
    x.clamp(0.0, 1.0).sum().backward();
    CHECK_VALUES(*x.grad(), {0, 1, 1, 1, 0});                           // bounds are inclusive
}

static void inplace_math() {
    tensor<double> a({{-1.0, 2.0}, {-3.0, 4.0}});
    auto alias = a;                                                     // same storage
    a.abs_();
    CHECK_VALUES(alias, {1, 2, 3, 4});
    a.neg_();
    CHECK_VALUES(alias, {-1, -2, -3, -4});
    a.neg_().square_().sqrt_();
    CHECK_VALUES(a, {1, 2, 3, 4});
    CHECK(&a.clamp_(1.5, 3.5) == &a);
    CHECK_VALUES(a, {1.5, 2, 3, 3.5});
    a.clamp_min_(2.0).clamp_max_(3.0);
    CHECK_VALUES(a, {2, 2, 3, 3});
    a.maximum_(tensor<double>({2.5, 0.0}));                             // broadcast right side
    CHECK_VALUES(a, {2.5, 2, 3, 3});
    a.minimum_(2.6);
    CHECK_VALUES(a, {2.5, 2, 2.6, 2.6});
    tensor<double> e({0.0, 1.0});
    e.exp_().log_();
    CHECK_VALUES(e, {0, 1});
    tensor<double> r({1.4, -1.6});
    r.round_();
    CHECK_VALUES(r, {1, -2});
    r.floor_().ceil_().trunc_().sign_();
    CHECK_VALUES(r, {1, -1});

    // a strided target is written element by element through the view
    tensor<double> m({{-1.0, -2.0}, {-3.0, -4.0}});
    m.transpose(0, 1).abs_();
    CHECK_VALUES(m, {1, 2, 3, 4});
    m.select(0, 1).neg_();
    CHECK_VALUES(m, {1, 2, -3, -4});

    // contract: const views are read-only, empty tensors are fine
    const tensor<double> c({1.0, 2.0});
    auto cv = c.view();
    CHECK_THROWS(cv.abs_(), std::exception);
    CHECK_THROWS(cv.neg_(), std::exception);
    CHECK_THROWS(cv.maximum_(1.0), std::exception);
    tensor<double> empty = tensor<double>::zeros({0});
    empty.abs_().neg_();
    CHECK(empty.size() == 0);
    tensor<int> ints({-1, 2});
    ints.abs_().neg_();
    CHECK_VALUES(ints, {-1, -2});
}

static void free_functions() {
    tensor<double> t({{1, 5, 3}, {4, 2, 6}});
    CHECK_VALUES(cognitive::min(t), {1});
    CHECK_VALUES(cognitive::max(t), {6});
    CHECK_VALUES(cognitive::max(t, 1), {5, 6});
    CHECK_VALUES(cognitive::min(t, 0, true), {1, 2, 3});
    CHECK(cognitive::min(t, 0, true).shape() == (shape_t{1, 3}));
    CHECK_VALUES(cognitive::sum(t), {21});
    CHECK_VALUES(cognitive::sum(t, 1), {9, 12});
    CHECK_VALUES(cognitive::mean(t, 0), {2.5, 3.5, 4.5});
    CHECK_VALUES(cognitive::mean(t), {3.5});
    CHECK(cognitive::all(t > 0.0) && !cognitive::any(t > 10.0));
    CHECK_VALUES(cognitive::all(t > 3.0, 1), {0, 0});
    CHECK_VALUES(cognitive::dot(t, t.transpose(0, 1)), {35, 32, 32, 56});
    CHECK_VALUES(cognitive::matmul(t, t.transpose(0, 1)), {35, 32, 32, 56});
    CHECK_VALUES(cognitive::add(t, t), {2, 10, 6, 8, 4, 12});
    CHECK_VALUES(cognitive::subtract(t, t), {0, 0, 0, 0, 0, 0});
    CHECK_VALUES(cognitive::multiply(t, t), {1, 25, 9, 16, 4, 36});
    CHECK_VALUES(cognitive::divide(t, t), {1, 1, 1, 1, 1, 1});

    // views keep writability
    cognitive::transpose(t, 0, 1)(0, 1) = 40;                           // t(1, 0)
    CHECK(t.at({1, 0}) == 40);
    CHECK(cognitive::transpose(t, 0, 1).shape() == (shape_t{3, 2}));
    const tensor<double>& ct = t;
    CHECK(cognitive::transpose(ct, 0, 1).is_read_only());
    CHECK(cognitive::reshape(t, {3, 2}).shape() == (shape_t{3, 2}));
    CHECK(cognitive::flatten(t).shape() == (shape_t{6}));
    CHECK(cognitive::unsqueeze(t, 0).shape() == (shape_t{1, 2, 3}));
    CHECK(cognitive::squeeze(cognitive::unsqueeze(t, 0)).shape() == (shape_t{2, 3}));
    CHECK(cognitive::permute(t, {1, 0}).shape() == (shape_t{3, 2}));
    CHECK(cognitive::select(t, 0, 1).shape() == (shape_t{3}));
    CHECK(cognitive::expand(tensor<double>({1.0, 2.0}), {3, 2}).shape() == (shape_t{3, 2}));
    CHECK_VALUES(cognitive::diagonal(t), {1, 2});
    auto cp = cognitive::copy(t);
    CHECK(!cp.shares_storage_with(t));
    CHECK(!cognitive::detach(t).requires_grad());
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    unary();
    pairwise();
    clamping();
    inplace_math();
    free_functions();
    return test::exit_code();
}
