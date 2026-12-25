// Edge cases that used to be undefined behaviour or silently wrong: integer overflow / division by zero,
// sum / mean accumulation, lossy scalar conversion, NaN in max / argmax, in-place changes under autograd.
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::tensor;
namespace ag = cognitive::autograd;

constexpr double nan_ = std::numeric_limits<double>::quiet_NaN();

static void integer_arithmetic() {
    constexpr int imax = std::numeric_limits<int>::max(), imin = std::numeric_limits<int>::min();
    tensor<int> a({imax, 5}), one({1, 1}), zero({0, 1}), minus_one({-1, -1});

    CHECK_THROWS(a + one, std::overflow_error);
    CHECK_THROWS(tensor<int>({imin, 0}) - one, std::overflow_error);
    CHECK_THROWS(a * tensor<int>({2, 2}), std::overflow_error);
    CHECK_THROWS(tensor<int>({imin, 1}) / minus_one, std::overflow_error);
    CHECK_THROWS(-tensor<int>({imin, 1}), std::overflow_error);
    CHECK_THROWS(abs(tensor<int>({imin, 1})), std::overflow_error);
    CHECK_THROWS(square(tensor<int>({65536, 1})), std::overflow_error);
    CHECK_THROWS(a / zero, std::domain_error);
    CHECK_THROWS(tensor<bool>({true, true}) / tensor<bool>({true, false}), std::domain_error);
    CHECK_THROWS(tensor<std::uint32_t>({1u, 1u}) / tensor<std::uint32_t>({1u, 0u}), std::domain_error);

    // narrow signed types are checked against their own range
    CHECK_THROWS(tensor<std::int8_t>({100}) + tensor<std::int8_t>({100}), std::overflow_error);
    CHECK_EQ((tensor<std::int8_t>({100}) + tensor<std::int8_t>({27})).at({0}), 127);

    // valid results are untouched, including the edges
    CHECK_EQ((a - one).at({0}), imax - 1);
    CHECK_EQ((tensor<int>({imin, 7}) / one).at({0}), imin);
    CHECK_EQ((tensor<int>({-7, 7}) / tensor<int>({2, 2})).at({0}), -3);
    CHECK_EQ(abs(tensor<int>({-5})).at({0}), 5);

    // unsigned arithmetic is modular, also for types narrower than int (65535 * 65535 must not hit int overflow)
    CHECK_EQ((tensor<std::uint16_t>({65535}) * tensor<std::uint16_t>({65535})).at({0}), 1);
    CHECK_EQ((tensor<std::uint8_t>({0}) - tensor<std::uint8_t>({1})).at({0}), 255);

    // a failed in-place operation leaves the target as it was
    tensor<int> t({1, 2, imax});
    CHECK_THROWS(t += tensor<int>({1, 1, 1}), std::overflow_error);
    CHECK_EQ(t.at({0}), 1);
    CHECK_EQ(t.at({1}), 2);
    tensor<int> u({4, 8, 0});
    CHECK_THROWS(u /= tensor<int>({2, 2, 0}), std::domain_error);
    CHECK_EQ(u.at({0}), 4);
    tensor<int> v({1, imin});
    CHECK_THROWS(v.abs_(), std::overflow_error);
    CHECK_EQ(v.at({0}), 1);

    // floating point is unchanged: no error, ieee results
    CHECK(std::isinf((tensor<double>({1.0}) / tensor<double>({0.0})).at({0})));
}

static void sum_and_mean() {
    // int8: 300 elements of 1: the sum 300 does not fit, the mean 1 does
    tensor<std::int8_t> ones = tensor<std::int8_t>::full({300}, 1);
    CHECK_THROWS(ones.sum(), std::overflow_error);
    CHECK_EQ(static_cast<int>(ones.mean().item()), 1);
    // partial sums may leave the range when the total does not
    tensor<std::int8_t> mixed({100, 100, -100});
    CHECK_EQ(static_cast<int>(mixed.sum().item()), 100);
    // int64 extremes cancel exactly
    constexpr auto big = std::numeric_limits<std::int64_t>::max();
    CHECK_EQ(tensor<std::int64_t>({big, 1, -1}).sum().item(), big);
    // along a dimension
    tensor<std::int8_t> m = tensor<std::int8_t>::full({2, 300}, 1);
    CHECK_EQ(static_cast<int>(m.mean(1).at({0})), 1);
    CHECK_THROWS(m.sum(1), std::overflow_error);
    // unsigned sums wrap like unsigned arithmetic, but the mean is exact
    tensor<std::uint8_t> u = tensor<std::uint8_t>::full({300}, 200);
    CHECK_EQ(static_cast<int>(u.sum().item()), (300 * 200) % 256);
    CHECK_EQ(static_cast<int>(u.mean().item()), 200);

    // float: 1 + 2^24 * 1e-... naive float summation loses every small term
    tensor<float> f = tensor<float>::full({1 << 20}, 0.1f);
    const double exact = (1 << 20) * static_cast<double>(0.1f);
    CHECK(std::fabs(static_cast<double>(f.sum().item()) - exact) <= exact * 1e-7);
    tensor<float> bigsmall({16777216.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    CHECK_EQ(bigsmall.sum().item(), 16777220.0f);   // naive float gives 16777216
    // non finite data still gives the ieee answer
    CHECK(std::isinf(tensor<double>({1.0, std::numeric_limits<double>::infinity()}).sum().item()));
    CHECK(std::isnan(tensor<double>({1.0, nan_}).sum().item()));
    CHECK(std::isnan(tensor<double>({std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}).sum().item()));

    // mean divides in the wide type: gradient is 1/n for every element
    tensor<float> x = tensor<float>::full({4}, 2.0f);
    x.set_requires_grad(true);
    x.mean().backward();
    CHECK_EQ(x.grad()->at({0}), 0.25f);
    CHECK_EQ(tensor<double>({1.0, 2.0, 6.0}).mean().item(), 3.0);
    CHECK_EQ(tensor<double>({{1.0, 2.0}, {3.0, 4.0}}).mean(0).at({1}), 3.0);
}

static void scalar_conversion() {
    tensor<int> i({1, 2});
    CHECK_THROWS(i + 2.7, std::invalid_argument);
    CHECK_THROWS(2.7 + i, std::invalid_argument);
    CHECK_THROWS(i * nan_, std::invalid_argument);
    CHECK_THROWS(i + 1e300, std::invalid_argument);
    CHECK_THROWS(i + 4294967296LL, std::invalid_argument);
    CHECK_EQ((i + 2.0).at({0}), 3);
    CHECK_EQ((i + 2).at({1}), 4);
    CHECK_THROWS(i.maximum(0.5), std::invalid_argument);
    tensor<int> j({1});
    CHECK_THROWS(j += 0.5, std::invalid_argument);
    CHECK_EQ(j.at({0}), 1);

    tensor<std::uint8_t> u({1, 2});
    CHECK_THROWS(u + (-1), std::invalid_argument);
    CHECK_THROWS(u + 256, std::invalid_argument);
    CHECK_EQ((u + 255).at({0}), 0);   // value fits: then ordinary modular arithmetic

    tensor<float> f({1.0f});
    CHECK_THROWS(f + 1e300, std::invalid_argument);
    CHECK_EQ((f + 0.5).at({0}), 1.5f);                 // rounding is fine
    CHECK(std::isnan((f + nan_).at({0})));              // nan and inf are values, not errors
    CHECK(std::isinf((f * std::numeric_limits<double>::infinity()).at({0})));
    CHECK_THROWS(f.pow(1e300), std::invalid_argument);
}

static void nan_in_extrema() {
    const double v[3][3] = {{nan_, 1, 2}, {1, nan_, 2}, {1, 2, nan_}};
    for (const auto& row : v) {
        tensor<double> t({row[0], row[1], row[2]});
        CHECK(std::isnan(t.max().item()));
        CHECK(std::isnan(t.min().item()));
        const std::int64_t want = std::isnan(row[0]) ? 0 : std::isnan(row[1]) ? 1 : 2;
        CHECK_EQ(t.argmax().item(), want);
        CHECK_EQ(t.argmin().item(), want);
    }
    // along a dimension, per lane
    tensor<double> m({{1, nan_, 3}, {4, 5, 6}});
    CHECK(std::isnan(m.max(1).at({0})));
    CHECK_EQ(m.max(1).at({1}), 6.0);
    CHECK_EQ(m.argmax(1).at({0}), 1);
    CHECK_EQ(m.argmin(1).at({1}), 0);

    // gradient: shared by the NaNs (never 0 / 0)
    tensor<double> x({1.0, nan_, nan_, 2.0});
    x.set_requires_grad(true);
    x.max().backward();
    const auto g = x.grad();
    CHECK(g.has_value());
    CHECK_EQ(g->at({0}), 0.0);
    CHECK_EQ(g->at({1}), 0.5);
    CHECK_EQ(g->at({2}), 0.5);
    CHECK_EQ(g->at({3}), 0.0);
}

static void saved_tensor_versions() {
    // the case from the report: y = a * b, then b changes in place (b needs no grad)
    tensor<double> a({1.0, 2.0}, ag::requires_grad);
    tensor<double> b({3.0, 4.0});
    tensor<double> y = (a * b).sum();
    b += tensor<double>({1.0, 1.0});
    CHECK_THROWS(y.backward(), std::runtime_error);

    // untouched: fine, and the gradient is right
    tensor<double> a2({1.0, 2.0}, ag::requires_grad);
    tensor<double> b2({3.0, 4.0});
    (a2 * b2).sum().backward();
    CHECK_EQ(a2.grad()->at({1}), 4.0);

    // in-place change of something the backward does not read is allowed (add reads no values)
    tensor<double> a3({1.0, 2.0}, ag::requires_grad);
    tensor<double> b3({3.0, 4.0});
    tensor<double> y3 = (a3 + b3).sum();
    b3 += tensor<double>({1.0, 1.0});
    y3.backward();
    CHECK_EQ(a3.grad()->at({0}), 1.0);

    // the output of exp is read by its backward
    tensor<double> a4({0.0, 1.0}, ag::requires_grad);
    tensor<double> e = exp(a4);
    tensor<double> s = e.sum();
    e += tensor<double>({1.0, 1.0});
    CHECK_THROWS(s.backward(), std::runtime_error);

    // division: b changes, a does not need grad but b does
    tensor<double> n({1.0, 2.0});
    tensor<double> d({4.0, 8.0}, ag::requires_grad);
    tensor<double> q = (n / d).sum();
    n += tensor<double>({1.0, 1.0});
    CHECK_THROWS(q.backward(), std::runtime_error);

    // version counter itself
    tensor<double> w({1.0});
    const auto before = w.version();
    w += tensor<double>({1.0});
    CHECK(w.version() > before);
    tensor<double> view = w.view();
    CHECK_EQ(view.version(), w.version());
}

static void integer_matmul_overflow() {
    const int imax_ = std::numeric_limits<int>::max();
    const auto big = tensor<int>::full({1, 1}, imax_), two = tensor<int>::full({1, 1}, 2);
    const auto one = tensor<int>::full({1, 1}, 1);
    CHECK_THROWS(big.matmul(two), std::overflow_error);                   // multiply
    const std::vector<int> r{imax_, 1};
    const auto row = tensor<int>::from_flat({1, 2}, r), col = tensor<int>::full({2, 1}, 1);
    CHECK_THROWS(row.matmul(col), std::overflow_error);                   // accumulate
    CHECK_EQ(big.matmul(one).at({0, 0}), std::numeric_limits<int>::max());

    // large enough to run on worker threads: must throw, not terminate
    const auto huge = tensor<int>::full({128, 128}, 1 << 20);
    CHECK_THROWS(huge.matmul(huge), std::overflow_error);
}

int main() {
    integer_arithmetic();
    sum_and_mean();
    scalar_conversion();
    nan_in_extrema();
    saved_tensor_versions();
    integer_matmul_overflow();
    return test::exit_code();
}
