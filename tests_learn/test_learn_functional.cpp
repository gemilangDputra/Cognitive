// learn::functional: embedding, dropout, layer_norm, batch_norm, flatten, conv1d, conv2d, conv3d.
// Values, shapes, gradients (checked against finite differences), modes and invalid arguments.
#include <cognitive_learn/functional/functional.hpp>

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace F = cognitive::learn::functional;

static tensor<double> pattern(shape_t shape, double scale = 0.37) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<double>(i) * scale) + 0.1 * static_cast<double>(i % 5);
    return tensor<double>::from_flat(std::move(shape), v);
}

static tensor<double> from(const shape_t& shape, const std::vector<double>& v) { return tensor<double>::from_flat(shape, v); }

/// The gradient of sum(fn(p) * w) with respect to p, by autograd and by central differences.
static void grad_check(const char* name, const tensor<double>& start, const std::function<tensor<double>(const tensor<double>&)>& fn,
                       double tol = 1e-5) {
    const std::vector<double> base = test::flat(start);
    const tensor<double> probe = fn(start);
    const tensor<double> w = pattern(probe.shape(), 0.91);

    tensor<double> p = from(start.shape(), base);
    p.set_requires_grad(true);
    (fn(p) * w).sum().backward();
    CHECK(p.grad().has_value());
    if (!p.grad().has_value()) { std::cerr << name << ": no gradient\n"; return; }
    const std::vector<double> analytic = test::flat(*p.grad());

    std::vector<double> numeric(base.size());
    const double h = 1e-6;
    cognitive::autograd::no_grad_guard guard;
    for (std::size_t i = 0; i < base.size(); ++i) {
        auto up = base, down = base;
        up[i] += h;
        down[i] -= h;
        const double fu = (fn(from(start.shape(), up)) * w).sum().item();
        const double fd = (fn(from(start.shape(), down)) * w).sum().item();
        numeric[i] = (fu - fd) / (2 * h);
    }
    const bool ok = test::close(analytic, numeric, tol);
    if (!ok) std::cerr << name << ": gradient differs from finite differences\n";
    CHECK(ok);
}

// An id type the library knows nothing about: a fixed-point number with two decimals.
struct fixed_id {
    long long raw{};
    constexpr fixed_id() = default;
    constexpr fixed_id(long long whole) : raw(whole * 100) {}
    constexpr explicit operator long double() const { return static_cast<long double>(raw) / 100.0L; }
    friend constexpr fixed_id operator+(fixed_id a, fixed_id b) { fixed_id r; r.raw = a.raw + b.raw; return r; }
    friend constexpr fixed_id operator-(fixed_id a, fixed_id b) { fixed_id r; r.raw = a.raw - b.raw; return r; }
    friend constexpr fixed_id operator*(fixed_id a, fixed_id b) { fixed_id r; r.raw = a.raw * b.raw / 100; return r; }
    friend constexpr bool operator==(fixed_id a, fixed_id b) { return a.raw == b.raw; }
    friend constexpr bool operator<(fixed_id a, fixed_id b) { return a.raw < b.raw; }
};
static_assert(cognitive::properties::number_like<fixed_id>);
static_assert(!cognitive::properties::number_like<std::string>);

static void embedding_user_defined_ids() {
    const auto wf = tensor<float>::from_flat({4, 1}, std::vector<float>{5, 6, 7, 8});
    fixed_id half;
    half.raw = 50;
    const auto ids = tensor<fixed_id>::from_flat({3}, std::vector<fixed_id>{fixed_id{2}, fixed_id{0}, fixed_id{3}});
    CHECK(test::close(test::flat(F::embedding(ids, wf)), {7, 5, 8}));
    CHECK_THROWS(F::embedding(tensor<fixed_id>::from_flat({1}, std::vector<fixed_id>{half}), wf), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<fixed_id>::from_flat({1}, std::vector<fixed_id>{fixed_id{4}}), wf), std::out_of_range);
}

static bool same(const tensor<double>& a, const tensor<double>& b) {
    return a.shape() == b.shape() && test::close(test::flat(a), test::flat(b));
}

static void conv_forms() {
    const auto x = pattern({2, 3, 6, 6});
    const auto w = pattern({4, 3, 3, 3}, 0.53);
    const auto b = pattern({4}, 0.11);

    // the same result as the core op, with and without a bias
    CHECK(same(F::conv2d(x, w, b), cognitive::conv2d(x, w, b)));
    CHECK(same(F::conv2d(x, w), cognitive::conv2d(x, w)));
    CHECK(F::conv2d(x, w).shape() == (shape_t{2, 4, 4, 4}));

    // plain numbers mean "the same in every dimension", and agree with the options struct
    cognitive::conv2d_options o;
    o.stride = {2, 2};
    o.padding = {1, 1};
    CHECK(F::conv2d(x, w, b, 2, 1).shape() == (shape_t{2, 4, 3, 3}));
    CHECK(same(F::conv2d(x, w, b, 2, 1), F::conv2d(x, w, b, o)));
    CHECK(same(F::conv2d(x, w, 2, 1), F::conv2d(x, w, o)));
    CHECK(same(F::conv2d(x, w, b, 2, 1), cognitive::conv2d(x, w, b, o)));

    // one value per dimension, through the options struct
    CHECK(same(F::conv2d(x, w, b, cognitive::conv2d_options{.stride = {2, 1}, .padding = {1, 0}}),
               cognitive::conv2d(x, w, b, cognitive::conv2d_options{.stride = {2, 1}, .padding = {1, 0}})));
    CHECK(F::conv2d(x, w, b, cognitive::conv2d_options{.stride = {2, 1}, .padding = {1, 0}}).shape() == (shape_t{2, 4, 3, 4}));

    // dilation and groups (depthwise: 3 groups of 1 channel)
    const auto wd = pattern({6, 1, 3, 3}, 0.29);
    const auto yd = F::conv2d(x, wd, 1, 1, 2, 3);
    CHECK(yd.shape() == (shape_t{2, 6, 4, 4}));
    CHECK(same(yd, cognitive::conv2d(x, wd, cognitive::conv2d_options{.stride = {1, 1}, .padding = {1, 1}, .dilation = {2, 2}, .groups = 3})));

    // one sample without a batch dimension gives an output without one
    const auto x1 = pattern({3, 6, 6});
    CHECK(F::conv2d(x1, w, b, 1, 1).shape() == (shape_t{4, 6, 6}));

    // the other two dimensionalities
    const auto s = pattern({2, 3, 9});
    const auto ws = pattern({4, 3, 3}, 0.41);
    CHECK(same(F::conv1d(s, ws, 2, 1), cognitive::conv1d(s, ws, cognitive::conv1d_options{.stride = {2}, .padding = {1}})));
    CHECK(F::conv1d(s, ws, pattern({4}, 0.2), 1, 0, 2).shape() == (shape_t{2, 4, 5}));
    const auto v = pattern({1, 2, 4, 5, 5});
    const auto wv = pattern({3, 2, 2, 2, 2}, 0.33);
    CHECK(same(F::conv3d(v, wv, 1, 1), cognitive::conv3d(v, wv, cognitive::conv3d_options{.padding = {1, 1, 1}})));
    CHECK(F::conv3d(v, wv).shape() == (shape_t{1, 3, 3, 4, 4}));

    // a named backend is passed on
    CHECK(same(F::conv2d<cognitive::backend::native>(x, w, b, 2, 1), F::conv2d(x, w, b, 2, 1)));
}

static void conv_gradients() {
    const auto x = pattern({2, 2, 5, 5});
    const auto w = pattern({3, 2, 3, 3}, 0.53);
    const auto b = pattern({3}, 0.11);
    grad_check("conv2d input", x, [&](const tensor<double>& p) { return F::conv2d(p, w, b, 2, 1); });
    grad_check("conv2d weight", w, [&](const tensor<double>& p) { return F::conv2d(x, p, b, 2, 1); });
    grad_check("conv2d bias", b, [&](const tensor<double>& p) { return F::conv2d(x, w, p, 2, 1); });

    const auto s = pattern({2, 4, 8});
    const auto ws = pattern({4, 2, 3}, 0.41);
    grad_check("conv1d groups dilation", ws, [&](const tensor<double>& p) { return F::conv1d(s, p, 1, 1, 2, 2); });
    const auto v = pattern({1, 2, 4, 4, 4});
    const auto wv = pattern({2, 2, 2, 2, 2}, 0.33);
    grad_check("conv3d weight", wv, [&](const tensor<double>& p) { return F::conv3d(v, p, 1, 1); });

    // no gradient is recorded without requires_grad, or under no_grad
    CHECK(!F::conv2d(x, w, b).requires_grad());
    auto wg = from(w.shape(), test::flat(w));
    wg.set_requires_grad(true);
    CHECK(F::conv2d(x, wg, b).requires_grad());
    cognitive::autograd::no_grad_guard guard;
    CHECK(!F::conv2d(x, wg, b).requires_grad());
}

static void conv_errors() {
    const auto x = pattern({2, 3, 6, 6});
    const auto w = pattern({4, 3, 3, 3}, 0.53);
    CHECK_THROWS(F::conv2d(pattern({3, 8}), w), std::invalid_argument);                  // input rank
    CHECK_THROWS(F::conv2d(x, pattern({4, 2, 3, 3})), std::invalid_argument);            // channels
    CHECK_THROWS(F::conv2d(x, w, 1, 0, 1, 2), std::invalid_argument);                    // groups does not divide
    CHECK_THROWS(F::conv2d(x, w, 0), std::invalid_argument);                             // stride 0
    CHECK_THROWS(F::conv2d(x, w, 1, 0, 0), std::invalid_argument);                       // dilation 0
    CHECK_THROWS(F::conv2d(x, w, pattern({5}, 0.1)), std::invalid_argument);             // bias shape
    CHECK_THROWS(F::conv2d(pattern({1, 3, 2, 2}), w), std::invalid_argument);            // kernel larger than input
}

static void embedding_values() {
    const auto w = from({4, 3}, {0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32});
    const auto ids = tensor<std::int64_t>::from_flat({2, 3}, std::vector<std::int64_t>{3, 0, 1, 1, 1, 2});
    const auto y = F::embedding(ids, w);
    CHECK(y.shape() == (shape_t{2, 3, 3}));
    CHECK(test::close(test::flat(y), {30, 31, 32, 0, 1, 2, 10, 11, 12, 10, 11, 12, 10, 11, 12, 20, 21, 22}));

    // ids as float (what the tokenizer produces) and as an unsigned type
    const auto fids = tensor<float>::from_flat({3}, std::vector<float>{2.0f, 0.0f, 3.0f});
    const auto wf = tensor<float>::from_flat({4, 1}, std::vector<float>{5, 6, 7, 8});
    CHECK(test::close(test::flat(F::embedding(fids, wf)), {7, 5, 8}));
    const auto uids = tensor<std::uint8_t>::from_flat({2}, std::vector<std::uint8_t>{1, 3});
    CHECK(test::close(test::flat(F::embedding(uids, wf)), {6, 8}));

    // a 0-d id gives one row, an empty id list gives an empty result
    const auto one = tensor<std::int64_t>::full({}, 2);
    CHECK(F::embedding(one, w).shape() == (shape_t{3}));
    const auto none = tensor<std::int64_t>::zeros({0});
    CHECK(F::embedding(none, w).shape() == (shape_t{0, 3}));

    // a non-contiguous id tensor and a non-contiguous weight are read by logical position
    const auto ids_t = tensor<std::int64_t>::from_flat({3, 2}, std::vector<std::int64_t>{0, 1, 2, 3, 1, 0}).transpose(0, 1);
    CHECK(test::close(test::flat(F::embedding(ids_t, wf)), {5, 7, 6, 6, 8, 5}));
    const auto wt = from({3, 4}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}).transpose(0, 1);   // {4, 3}
    CHECK(test::close(test::flat(F::embedding(tensor<std::int64_t>::from_flat({1}, std::vector<std::int64_t>{1}), wt)), {1, 5, 9}));
}

static void embedding_gradient() {
    const auto w0 = pattern({5, 3});
    const auto ids = tensor<std::int64_t>::from_flat({2, 3}, std::vector<std::int64_t>{4, 0, 4, 1, 1, 1});
    grad_check("embedding", w0, [&](const tensor<double>& w) { return F::embedding(ids, w); });

    // repeated ids add up; rows never read get zero; the padding row gets none
    auto w = from({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    w.set_requires_grad(true);
    const auto pid = tensor<std::int64_t>::from_flat({4}, std::vector<std::int64_t>{2, 0, 2, 3});
    F::embedding(pid, w, 0).sum().backward();
    CHECK(test::close(test::flat(*w.grad()), {0, 0, 0, 0, 2, 2, 1, 1}));

    // no gradient is recorded without requires_grad, or under no_grad
    const auto plain = from({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    CHECK(!F::embedding(pid, plain).requires_grad());
    cognitive::autograd::no_grad_guard guard;
    CHECK(!F::embedding(pid, w).requires_grad());
}

static void embedding_errors() {
    const auto w = pattern({4, 3});
    CHECK_THROWS(F::embedding(tensor<std::int64_t>::from_flat({1}, std::vector<std::int64_t>{4}), w), std::out_of_range);
    CHECK_THROWS(F::embedding(tensor<std::int64_t>::from_flat({1}, std::vector<std::int64_t>{-1}), w), std::out_of_range);
    CHECK_THROWS(F::embedding(tensor<double>::from_flat({1}, std::vector<double>{1.5}), w), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<double>::from_flat({1}, std::vector<double>{std::nan("")}), w), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<double>::from_flat({1}, std::vector<double>{-0.5}), w), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<double>::from_flat({1}, std::vector<double>{4.0}), w), std::out_of_range);
    CHECK_THROWS(F::embedding(tensor<std::int64_t>::zeros({1}), pattern({4})), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<std::int64_t>::zeros({1}), pattern({2, 2, 2})), std::invalid_argument);
    CHECK_THROWS(F::embedding(tensor<std::int64_t>::zeros({1}), w, 4), std::out_of_range);   // padding_idx outside the table
}

static void dropout_behaviour() {
    const auto x = tensor<double>::ones({100, 100});

    // not training, or p == 0: the input itself
    CHECK(test::close(test::flat(F::dropout(x, 0.7, false)), test::flat(x)));
    CHECK(test::close(test::flat(F::dropout(x, 0.0)), test::flat(x)));
    CHECK(F::dropout(x, 0.7, false).shares_storage_with(x));

    // p == 1: everything zero, and the gradient is zero too
    CHECK(test::close(test::flat(F::dropout(pattern({3, 4}), 1.0)), std::vector<double>(12, 0.0)));

    // 0 < p < 1: every element is 0 or 1 / (1 - p), about a fraction p is dropped, and the mean is kept
    cognitive::random::seed(1234);
    const auto y = test::flat(F::dropout(x, 0.25));
    std::size_t zeros = 0;
    double total = 0;
    bool only_two_values = true;
    for (double v : y) {
        if (v == 0.0) ++zeros;
        else if (std::fabs(v - 1.0 / 0.75) > 1e-12) only_two_values = false;
        total += v;
    }
    CHECK(only_two_values);
    CHECK(std::fabs(static_cast<double>(zeros) / static_cast<double>(y.size()) - 0.25) < 0.02);
    CHECK(std::fabs(total / static_cast<double>(y.size()) - 1.0) < 0.03);

    // the same seed gives the same mask, another call another mask
    cognitive::random::seed(9);
    const auto a = test::flat(F::dropout(x, 0.5));
    cognitive::random::seed(9);
    const auto b = test::flat(F::dropout(x, 0.5));
    const auto c = test::flat(F::dropout(x, 0.5));
    CHECK(a == b);
    CHECK(a != c);

    // the gradient is the mask: kept elements get 1 / (1 - p), dropped ones 0
    auto g = tensor<double>::ones({50, 20});
    g.set_requires_grad(true);
    cognitive::random::seed(5);
    const auto out = F::dropout(g, 0.4);
    out.sum().backward();
    CHECK(test::close(test::flat(*g.grad()), test::flat(out)));

    // the shape and a float element type are kept
    CHECK(F::dropout(tensor<float>::ones({2, 3, 4}), 0.5).shape() == (shape_t{2, 3, 4}));

    CHECK_THROWS(F::dropout(x, -0.1), std::invalid_argument);
    CHECK_THROWS(F::dropout(x, 1.1), std::invalid_argument);
    CHECK_THROWS(F::dropout(x, std::nan("")), std::invalid_argument);
}

static void layer_norm_values() {
    const auto x = from({2, 4}, {1, 2, 3, 4, 10, 20, 30, 60});
    const auto y = F::layer_norm(x, {4});
    CHECK(y.shape() == x.shape());
    // each row: mean 0 and variance 1 / (1 + eps / var) by the biased variance
    const auto v = test::flat(y);
    for (int r = 0; r < 2; ++r) {
        double mean = 0, var = 0;
        for (int k = 0; k < 4; ++k) mean += v[r * 4 + k] / 4;
        for (int k = 0; k < 4; ++k) var += (v[r * 4 + k] - mean) * (v[r * 4 + k] - mean) / 4;
        CHECK(std::fabs(mean) < 1e-9);
        CHECK(std::fabs(var - 1.0) < 1e-4);
    }
    // by hand: row 0 has mean 2.5 and variance 1.25
    CHECK(std::fabs(v[0] - (1 - 2.5) / std::sqrt(1.25 + 1e-5)) < 1e-12);

    // scale and shift, and a larger eps
    const auto gamma = from({4}, {1, 2, 3, 4});
    const auto beta = from({4}, {0.5, 0.5, -1, 0});
    const auto z = test::flat(F::layer_norm(x, {4}, gamma, beta, 0.1));
    CHECK(std::fabs(z[0] - ((1 - 2.5) / std::sqrt(1.25 + 0.1) * 1 + 0.5)) < 1e-12);
    CHECK(std::fabs(z[3] - ((4 - 2.5) / std::sqrt(1.25 + 0.1) * 4 + 0.0)) < 1e-12);

    // several trailing dimensions: each {2, 3} block is one group
    const auto x3 = pattern({2, 2, 3});
    const auto n3 = test::flat(F::layer_norm(x3, {2, 3}));
    for (int s = 0; s < 2; ++s) {
        double mean = 0;
        for (int k = 0; k < 6; ++k) mean += n3[s * 6 + k] / 6;
        CHECK(std::fabs(mean) < 1e-9);
    }
    // a tensor of exactly the normalized shape, and a long batch
    CHECK(F::layer_norm(pattern({3}), {3}).shape() == (shape_t{3}));
    CHECK(F::layer_norm(pattern({2, 3, 5, 4}), {4}).shape() == (shape_t{2, 3, 5, 4}));
    // a view that is not contiguous
    const auto tr = test::flat(F::layer_norm(pattern({4, 3}).transpose(0, 1), {4}));
    CHECK(test::close(tr, test::flat(F::layer_norm(from({3, 4}, test::flat(pattern({4, 3}).transpose(0, 1))), {4}))));
    // a constant row has variance 0: the output is 0, not NaN
    CHECK(test::close(test::flat(F::layer_norm(tensor<double>::full({1, 3}, 7.0), {3})), {0, 0, 0}));
}

static void layer_norm_gradient() {
    const auto x = pattern({3, 5});
    const auto gamma = pattern({5}, 0.5);
    const auto beta = pattern({5}, 0.2);
    grad_check("layer_norm x", x, [&](const tensor<double>& t) { return F::layer_norm(t, {5}); });
    grad_check("layer_norm x affine", x, [&](const tensor<double>& t) { return F::layer_norm(t, {5}, gamma, beta); });
    grad_check("layer_norm gamma", gamma, [&](const tensor<double>& t) { return F::layer_norm(x, {5}, t, beta); });
    grad_check("layer_norm beta", beta, [&](const tensor<double>& t) { return F::layer_norm(x, {5}, gamma, t); });
    grad_check("layer_norm 2 dims", pattern({2, 2, 3}), [&](const tensor<double>& t) { return F::layer_norm(t, {2, 3}); });
}

static void layer_norm_errors() {
    const auto x = pattern({2, 4});
    CHECK_THROWS(F::layer_norm(x, {3}), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, {2}), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, {2, 4, 1}), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, shape_t{}), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, {4}, -1.0), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, {4}, pattern({3}), pattern({4})), std::invalid_argument);
    CHECK_THROWS(F::layer_norm(x, {4}, pattern({4}), pattern({1, 4})), std::invalid_argument);
}

static void batch_norm_values() {
    // {N = 4, C = 2}: channel 0 holds 1 2 3 4, channel 1 holds 10 10 10 20
    const auto x = from({4, 2}, {1, 10, 2, 10, 3, 10, 4, 20});
    auto rm = tensor<double>::zeros({2});
    auto rv = tensor<double>::ones({2});
    const auto y = test::flat(F::batch_norm(x, rm, rv, true));
    // channel 0: mean 2.5, biased variance 1.25
    CHECK(std::fabs(y[0] - (1 - 2.5) / std::sqrt(1.25 + 1e-5)) < 1e-12);
    for (int c = 0; c < 2; ++c) {
        double mean = 0;
        for (int n = 0; n < 4; ++n) mean += y[n * 2 + c] / 4;
        CHECK(std::fabs(mean) < 1e-9);
    }
    // running statistics: (1 - 0.1) * old + 0.1 * batch, the variance unbiased (count 4: * 4 / 3)
    const auto m = test::flat(rm);
    const auto v = test::flat(rv);
    CHECK(std::fabs(m[0] - 0.25) < 1e-12);
    CHECK(std::fabs(m[1] - 0.1 * 12.5) < 1e-12);
    CHECK(std::fabs(v[0] - (0.9 + 0.1 * 1.25 * 4.0 / 3.0)) < 1e-12);
    CHECK(std::fabs(v[1] - (0.9 + 0.1 * 18.75 * 4.0 / 3.0)) < 1e-12);

    // evaluation uses the running statistics and leaves them alone
    auto em = from({2}, {2.0, 10.0});
    auto ev = from({2}, {4.0, 25.0});
    const auto before_m = test::flat(em), before_v = test::flat(ev);
    const auto z = test::flat(F::batch_norm(x, em, ev, false, 0.1, 0.0));
    CHECK(std::fabs(z[0] - (1 - 2.0) / 2.0) < 1e-12);
    CHECK(std::fabs(z[1] - (10 - 10.0) / 5.0) < 1e-12);
    CHECK(std::fabs(z[7] - (20 - 10.0) / 5.0) < 1e-12);
    CHECK(test::flat(em) == before_m && test::flat(ev) == before_v);

    // scale and shift per channel
    const auto gamma = from({2}, {2, 3});
    const auto beta = from({2}, {1, -1});
    auto m2 = tensor<double>::zeros({2});
    auto v2 = tensor<double>::ones({2});
    const auto s = test::flat(F::batch_norm(x, m2, v2, gamma, beta, true));
    CHECK(std::fabs(s[0] - (y[0] * 2 + 1)) < 1e-12);
    CHECK(std::fabs(s[1] - (y[1] * 3 - 1)) < 1e-12);

    // {N, C, H, W}: statistics over N, H and W together
    const auto img = pattern({3, 2, 4, 5});
    auto m4 = tensor<double>::zeros({2});
    auto v4 = tensor<double>::ones({2});
    const auto out = F::batch_norm(img, m4, v4, true);
    CHECK(out.shape() == img.shape());
    const auto o = test::flat(out);
    for (int c = 0; c < 2; ++c) {
        double mean = 0;
        for (int n = 0; n < 3; ++n)
            for (int k = 0; k < 20; ++k) mean += o[(n * 2 + c) * 20 + k] / 60;
        CHECK(std::fabs(mean) < 1e-9);
    }

    // channel_dim 0: {C, N}
    auto m0 = tensor<double>::zeros({2});
    auto v0 = tensor<double>::ones({2});
    const auto t = test::flat(F::batch_norm(x.transpose(0, 1), m0, v0, true, 0.1, 1e-5, 0));
    auto m1 = tensor<double>::zeros({2});
    auto v1 = tensor<double>::ones({2});
    const auto ref = test::flat(F::batch_norm(x, m1, v1, true));
    for (int n = 0; n < 4; ++n)
        for (int c = 0; c < 2; ++c) CHECK(std::fabs(t[c * 4 + n] - ref[n * 2 + c]) < 1e-12);
    CHECK(test::close(test::flat(m0), test::flat(m1)));
    // a negative channel_dim counts from the end
    auto mn = tensor<double>::zeros({2});
    auto vn = tensor<double>::ones({2});
    CHECK(test::close(test::flat(F::batch_norm(x, mn, vn, true, 0.1, 1e-5, -1)), ref));

    // momentum 1 copies the batch statistics, momentum 0 keeps the old ones
    auto mm = tensor<double>::zeros({2});
    auto vm = tensor<double>::ones({2});
    F::batch_norm(x, mm, vm, true, 1.0);
    CHECK(std::fabs(test::flat(mm)[0] - 2.5) < 1e-12);
    auto mk = tensor<double>::zeros({2});
    auto vk = tensor<double>::ones({2});
    F::batch_norm(x, mk, vk, true, 0.0);
    CHECK(test::flat(mk) == (std::vector<double>{0, 0}) && test::flat(vk) == (std::vector<double>{1, 1}));
}

static void batch_norm_gradient() {
    const auto x = pattern({4, 3});
    const auto gamma = pattern({3}, 0.5);
    const auto beta = pattern({3}, 0.2);
    auto fresh = [] { return std::pair{tensor<double>::zeros({3}), tensor<double>::ones({3})}; };
    grad_check("batch_norm x", x, [&](const tensor<double>& t) {
        auto [m, v] = fresh();
        return F::batch_norm(t, m, v, gamma, beta, true);
    });
    grad_check("batch_norm gamma", gamma, [&](const tensor<double>& t) {
        auto [m, v] = fresh();
        return F::batch_norm(x, m, v, t, beta, true);
    });
    grad_check("batch_norm beta", beta, [&](const tensor<double>& t) {
        auto [m, v] = fresh();
        return F::batch_norm(x, m, v, gamma, t, true);
    });
    grad_check("batch_norm 3-d", pattern({2, 3, 4}), [&](const tensor<double>& t) {
        auto [m, v] = fresh();
        return F::batch_norm(t, m, v, true);
    });
    grad_check("batch_norm eval", x, [&](const tensor<double>& t) {
        auto m = from({3}, {0.2, -0.1, 0.3});
        auto v = from({3}, {1.5, 0.7, 2.0});
        return F::batch_norm(t, m, v, gamma, beta, false);
    });
    // the running statistics are not tracked by autograd
    auto m = tensor<double>::zeros({3});
    auto v = tensor<double>::ones({3});
    CHECK(!m.requires_grad() && !v.requires_grad());
    auto xr = pattern({4, 3});
    xr.set_requires_grad(true);
    F::batch_norm(xr, m, v, true).sum().backward();
    CHECK(!m.requires_grad() && !v.requires_grad());
}

static void batch_norm_errors() {
    auto m = tensor<double>::zeros({3});
    auto v = tensor<double>::ones({3});
    CHECK_THROWS(F::batch_norm(pattern({3}), m, v, true), std::invalid_argument);            // 1-d
    CHECK_THROWS(F::batch_norm(pattern({4, 2}), m, v, true), std::invalid_argument);         // 2 channels, 3 expected
    CHECK_THROWS(F::batch_norm(pattern({1, 3}), m, v, true), std::invalid_argument);         // one value per channel
    CHECK_THROWS(F::batch_norm(pattern({1, 3, 1}), m, v, true), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, true, 0.1, -1.0), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, true, 1.5), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, true, -0.1), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, true, 0.1, 1e-5, 2), std::out_of_range);
    auto bad = tensor<double>::zeros({4});
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), bad, v, true), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, bad, true), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, pattern({2}), pattern({3}), true), std::invalid_argument);
    CHECK_THROWS(F::batch_norm(pattern({4, 3}), m, v, pattern({3}), pattern({2}), true), std::invalid_argument);
    // one value per channel is fine for evaluation
    CHECK(F::batch_norm(pattern({1, 3}), m, v, false).shape() == (shape_t{1, 3}));
}

static void flatten_and_aggregate() {
    const auto x = pattern({2, 3, 4, 5});
    CHECK(F::flatten(x, 1).shape() == (shape_t{2, 60}));
    CHECK(F::flatten(x).shape() == (shape_t{120}));
    CHECK(F::flatten(x, 2, 3).shape() == (shape_t{2, 3, 20}));
    CHECK(F::flatten(x, -2).shape() == (shape_t{2, 3, 20}));
    // the activations are reachable from the same namespace
    const auto a = from({3}, {-1, 0, 2});
    CHECK(test::close(test::flat(F::relu(a)), {0, 0, 2}));
    CHECK(test::close(test::flat(F::softmax(a)), test::flat(cognitive::learn::activation::softmax(a))));
}

int main() {
    conv_forms();
    conv_gradients();
    conv_errors();
    embedding_values();
    embedding_user_defined_ids();
    embedding_gradient();
    embedding_errors();
    dropout_behaviour();
    layer_norm_values();
    layer_norm_gradient();
    layer_norm_errors();
    batch_norm_values();
    batch_norm_gradient();
    batch_norm_errors();
    flatten_and_aggregate();
    return test::exit_code();
}
