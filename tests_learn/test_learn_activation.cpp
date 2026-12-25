// The activation module of cognitive_learn: relu, gelu, tanh, sigmoid, softmax:
// values, gradients and the backend chooser.
#include <cmath>
#include <stdexcept>
#include <vector>

#include <cognitive_learn/activation/activation.hpp>

#include "tensor_util.hpp"

using cognitive::tensor;
namespace autograd = cognitive::autograd;
namespace be = cognitive::backend;
namespace cfg = cognitive::config;
namespace act = cognitive::learn::activation;

namespace {
    // Reference gelu and its derivative, in long double.
    long double gelu_ref(long double x) { return 0.5L * x * (1.0L + std::erf(x / std::sqrt(2.0L))); }
    long double gelu_slope_ref(long double x) {
        const long double pdf = std::exp(-x * x / 2.0L) / std::sqrt(2.0L * 3.14159265358979323846L);
        return 0.5L * (1.0L + std::erf(x / std::sqrt(2.0L))) + x * pdf;
    }

    tensor<float> pattern(cognitive::shape_t shape, double step) {
        std::size_t n = 1;
        for (auto e : shape) n *= e;
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<float>(3.0 * std::sin(step * static_cast<double>(i + 1)));
        return tensor<float>::from_flat(std::move(shape), v);
    }
}

static void values() {
    tensor<double> x({-2.0, -0.5, 0.0, 0.5, 2.0});
    CHECK_VALUES(act::relu(x), {0, 0, 0, 0.5, 2});
    CHECK_VALUES(act::tanh(x), {std::tanh(-2.0), std::tanh(-0.5), 0, std::tanh(0.5), std::tanh(2.0)});

    // gelu against the reference formula, and gelu(0) = 0, gelu(large) ~ x
    CHECK_VALUES(act::gelu(x), {static_cast<double>(gelu_ref(-2)), static_cast<double>(gelu_ref(-0.5)), 0,
                                static_cast<double>(gelu_ref(0.5)), static_cast<double>(gelu_ref(2))});
    CHECK_VALUES(act::gelu(tensor<double>({8.0})), {8.0});

    // sigmoid: the reference values, no overflow, in place
    CHECK_VALUES(act::sigmoid(x), {1 / (1 + std::exp(2.0)), 1 / (1 + std::exp(0.5)), 0.5, 1 / (1 + std::exp(-0.5)),
                                   1 / (1 + std::exp(-2.0))});
    CHECK_VALUES(act::sigmoid(tensor<double>({-800.0, 800.0})), {0, 1});
    auto y = x.copy();
    act::sigmoid_(y);
    CHECK(test::same_values(y, act::sigmoid(x), 0));

    tensor<double> u({0.4}, autograd::requires_grad);
    act::sigmoid(u).sum().backward();
    const double s = 1 / (1 + std::exp(-0.4));
    CHECK(std::abs(u.grad()->item() - s * (1 - s)) < 1e-12);

    // NaN propagates through relu and gelu
    tensor<double> n({std::numeric_limits<double>::quiet_NaN()});
    CHECK(std::isnan(act::relu(n).item()));
    CHECK(std::isnan(act::gelu(n).item()));

    // gradients
    tensor<double> g({-1.0, 2.0}, autograd::requires_grad);
    act::relu(g).sum().backward();
    CHECK_VALUES(*g.grad(), {0, 1});

    tensor<double> h({0.7}, autograd::requires_grad);
    act::gelu(h).sum().backward();
    CHECK(std::abs(h.grad()->item() - static_cast<double>(gelu_slope_ref(0.7L))) < 1e-9);

    tensor<double> t({0.3}, autograd::requires_grad);
    act::tanh(t).sum().backward();
    CHECK(std::abs(t.grad()->item() - (1 - std::tanh(0.3) * std::tanh(0.3))) < 1e-12);
}

static void softmax_values() {
    // a row
    tensor<double> r({1.0, 2.0, 3.0});
    const double e1 = std::exp(1.0), e2 = std::exp(2.0), e3 = std::exp(3.0), s = e1 + e2 + e3;
    CHECK_VALUES(act::softmax(r), {e1 / s, e2 / s, e3 / s});
    CHECK_VALUES(act::softmax(r, 0), {e1 / s, e2 / s, e3 / s});
    CHECK_VALUES(act::softmax(r, -1), {e1 / s, e2 / s, e3 / s});

    // along dimension 0 and 1 of a 2x3 matrix
    tensor<double> m({{1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}});
    CHECK_VALUES(act::softmax(m, 1), {e1 / s, e2 / s, e3 / s, e1 / s, e2 / s, e3 / s});
    CHECK_VALUES(act::softmax(m, 0), {0.5, 0.5, 0.5, 0.5, 0.5, 0.5});

    // large values do not overflow (the maximum is subtracted first)
    CHECK_VALUES(act::softmax(tensor<double>({1000.0, 1000.0})), {0.5, 0.5});
    CHECK_VALUES(act::softmax(tensor<double>({-1000.0, 0.0})), {0, 1});

    // every lane sums to one, also on a 3-d strided tensor
    tensor<float> p = pattern({4, 3, 5}, 0.7);
    for (std::ptrdiff_t d = 0; d < 3; ++d) {
        const auto sums = act::softmax(p, d).sum(d);
        CHECK(test::close(test::flat(sums), std::vector<double>(sums.size(), 1.0), 1e-5));
    }
    CHECK(act::softmax(p, 1).shape() == p.shape());
    CHECK(test::same_values(act::softmax(p.transpose(0, 2), 0), act::softmax<be::native>(p.transpose(0, 2), 0), 1e-6));

    // bad dimension is an error
    CHECK_THROWS(act::softmax(r, 3), std::exception);
}

static void softmax_gradient() {
    tensor<double> x({0.0, 0.0}, autograd::requires_grad);
    tensor<double> w({1.0, 0.0});
    (act::softmax(x, 0) * w).sum().backward();
    // y = [0.5, 0.5], dx = y * (w - sum(w y)) = [0.25, -0.25]
    CHECK_VALUES(*x.grad(), {0.25, -0.25});
}

static void backends() {
    const tensor<float> big = pattern({64, 64, 8}, 0.11);   // 32768 elements: large enough for `automatic`
    const tensor<float> small = pattern({3, 4}, 0.4);

    // native is the reference; the chooser never changes values
    const auto ref = act::softmax<be::native>(big, 1);
    CHECK(be::last_used() == be::kind::native);
    CHECK(test::same_values(act::softmax(big, 1), ref, 1e-5));
    CHECK(test::same_values(act::relu<be::native>(big), act::relu<be::automatic>(big), 0));
    CHECK(test::same_values(act::gelu<be::native>(big), act::gelu(big), 1e-5));
    CHECK(test::same_values(act::tanh<be::native>(big), act::tanh(big), 1e-6));
    CHECK(test::same_values(act::sigmoid<be::native>(big), act::sigmoid(big), 1e-6));

    // explicit eigen / blas / lapack have no softmax kernel: strict errors
    CHECK_THROWS(act::softmax<be::eigen>(small, 0), std::exception);
    CHECK_THROWS(act::softmax<be::blas>(small, 0), std::exception);

    // gelu has no Eigen kernel; the explicit form reports it
    CHECK_THROWS(act::gelu<be::eigen>(small), std::exception);

    if constexpr (cfg::has_eigen) {
        CHECK(test::same_values(act::relu<be::eigen>(big), act::relu<be::native>(big), 0));
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(test::same_values(act::sigmoid<be::eigen>(big), act::sigmoid<be::native>(big), 1e-6));
        CHECK(be::last_used() == be::kind::eigen);
        auto in_place = big.copy();
        be::enable_onednn(false);
        act::sigmoid_(in_place);
        CHECK(be::last_used() == be::kind::eigen);
        be::enable_onednn(true);
        CHECK(test::same_values(in_place, act::sigmoid<be::native>(big), 1e-6));
    }

    if constexpr (cfg::has_onednn) {
        // oneDNN: softmax, relu, gelu, tanh, sigmoid on float
        const auto dnn = act::softmax<be::onednn>(big, 1);
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(dnn, ref, 1e-5));
        CHECK(test::same_values(act::softmax<be::onednn>(small.transpose(0, 1), 0),
                                act::softmax<be::native>(small.transpose(0, 1), 0), 1e-6));

        CHECK(test::same_values(act::relu<be::onednn>(big), act::relu<be::native>(big), 0));
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(act::gelu<be::onednn>(big), act::gelu<be::native>(big), 1e-5));
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(act::tanh<be::onednn>(big), act::tanh<be::native>(big), 1e-6));
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(act::sigmoid<be::onednn>(big), act::sigmoid<be::native>(big), 1e-6));
        CHECK(be::last_used() == be::kind::onednn);

        // automatic picks oneDNN for large packed float, and stays native for small ones
        (void)act::softmax(big, 1);
        CHECK(be::last_used() == be::kind::onednn);
        (void)act::softmax(small, 1);
        CHECK(be::last_used() == be::kind::native);

        // with oneDNN switched off, automatic falls back to the generic loop
        be::enable_onednn(false);
        (void)act::softmax(big, 1);
        CHECK(be::last_used() == be::kind::native);
        be::enable_onednn(true);

        // oneDNN takes float only: the explicit form on double is an error
        CHECK_THROWS(act::softmax<be::onednn>(tensor<double>({1.0, 2.0}), 0), std::exception);
    }
}

int main() {
    values();
    softmax_values();
    softmax_gradient();
    backends();
    return test::exit_code();
}