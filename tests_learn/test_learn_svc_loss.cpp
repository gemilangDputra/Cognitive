// SVC and the focal, hinge and log-cosh losses: hand values, gradients, errors.
#include <cognitive_learn/classification/svc_classifier.hpp>
#include <cognitive_learn/loss/focal.hpp>
#include <cognitive_learn/loss/hinge.hpp>
#include <cognitive_learn/loss/log_cosh.hpp>
// Both used to be impossible to include together (namespace clash).
#include <cognitive_learn/classification/logistic_regression.hpp>
#include <cognitive_learn/loss/nll.hpp>
#include <cognitive/tensor/tensor.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "check.hpp"

using cognitive::tensor;
namespace loss = cognitive::learn::loss;
using cognitive::learn::svm_kernel;
using cognitive::learn::classification::svc_classifier;

static bool is_near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) < tol; }
static tensor<double> vec(std::vector<double> v) { return tensor<double>::from_flat({v.size()}, v); }

template<class F>
static void check_gradient(std::vector<double> v, F f) {
    auto x = vec(v);
    x.set_requires_grad(true);
    f(x).backward();
    const auto g = *x.grad();
    const double h = 1e-6;
    for (std::size_t i = 0; i < v.size(); ++i) {
        auto plus = v, minus = v;
        plus[i] += h;
        minus[i] -= h;
        CHECK(is_near(g.at({i}), (f(vec(plus)).item() - f(vec(minus)).item()) / (2 * h), 1e-5));
    }
}

int main() {
    const std::vector<double> z{-1.5, 0.2, 2.0};
    const auto sign = vec({1, -1, 1}), bits = vec({1, 0, 1}), t = vec({0.5, -0.5, 1.0});

    CHECK(is_near(loss::hinge(vec(z), sign).item(), (2.5 + 1.2 + 0.0) / 3));
    check_gradient(z, [&](const auto& p) { return loss::hinge(p, sign); });

    double focal = 0.0, lc = 0.0;
    const std::vector<double> labels{1, 0, 1}, targets{0.5, -0.5, 1.0};
    for (int i = 0; i < 3; ++i) {
        const double p = 1 / (1 + std::exp(-z[i])), pt = labels[i] == 1 ? p : 1 - p;
        focal += -(labels[i] == 1 ? 0.25 : 0.75) * std::pow(1 - pt, 2) * std::log(pt);
        lc += std::log(std::cosh(z[i] - targets[i]));
    }
    CHECK(is_near(loss::focal(vec(z), bits).item(), focal / 3));
    CHECK(is_near(loss::log_cosh(vec(z), t).item(), lc / 3));
    check_gradient(z, [&](const auto& p) { return loss::focal(p, bits); });
    check_gradient(z, [&](const auto& p) { return loss::log_cosh(p, t); });
    CHECK(std::isfinite(loss::focal(vec({-1e4, 1e4}), vec({1, 0})).item()));
    CHECK(std::isfinite(loss::log_cosh(vec({-1e4, 1e4}), vec({0, 0})).item()));
    CHECK_THROWS(loss::hinge(vec(z), bits), std::invalid_argument);
    CHECK_THROWS(loss::focal(vec(z), sign), std::invalid_argument);
    CHECK_THROWS(loss::focal(vec(z), bits, loss::reduction::mean, -1.0), std::invalid_argument);
    CHECK_THROWS(loss::log_cosh(vec(z), vec({1})), std::invalid_argument);

    // Binary (XOR needs the kernel) and three classes.
    const auto x = tensor<double>::from_flat({4, 2}, std::vector<double>{0, 0, 1, 1, 0, 1, 1, 0});
    const auto y = vec({0, 0, 1, 1});
    svc_classifier<double> xor_model({.C = 10.0, .gamma = 2.0});
    CHECK_THROWS(xor_model.predict(x), std::logic_error);
    xor_model.fit(x, y);
    const auto out = xor_model.predict(x);
    for (std::size_t i = 0; i < 4; ++i) CHECK(out.at({i}) == y.at({i}));
    CHECK(xor_model.decision_function(x).ndim() == 1);

    const auto x3 = tensor<double>::from_flat({6, 2}, std::vector<double>{0, 0, 0.2, 0.1, 5, 0, 5.1, 0.2, 0, 5, 0.1, 5.2});
    const auto y3 = vec({0, 0, 1, 1, 2, 2});
    svc_classifier<double> three({.kernel = svm_kernel::linear});
    three.fit(x3, y3);
    const auto out3 = three.predict(x3);
    for (std::size_t i = 0; i < 6; ++i) CHECK(out3.at({i}) == y3.at({i}));
    CHECK(three.decision_function(x3).ndim() == 2);
    CHECK_THROWS(three.fit(x3, vec({0, 0, 0, 0, 0, 0})), std::invalid_argument);
    CHECK_THROWS(svc_classifier<double>({.C = 0.0}), std::invalid_argument);
    return test::exit_code();
}
