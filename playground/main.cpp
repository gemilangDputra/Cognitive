#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/regression/linear_regressor.hpp>

using namespace cognitive;
using namespace cognitive::learn::regression;

template<device::kind D>
int run(const char* name) {
    // y = 3*x0 - 2*x1 + 5, tanpa noise
    const std::size_t n = 100;
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> xs(n * 2), ys(n);
    for (std::size_t i = 0; i < n; ++i) {
        xs[2 * i] = dist(rng);
        xs[2 * i + 1] = dist(rng);
        ys[i] = 3.0 * xs[2 * i] - 2.0 * xs[2 * i + 1] + 5.0;
    }
    const auto x = tensor<double, D>::from_flat({n, 2}, xs);
    const auto y = tensor<double, D>::from_flat({n}, ys);
    const auto x_new = tensor<double, D>::from_flat({2, 2}, std::vector<double>{1.0, 0.0, 0.0, 1.0});

    int fails = 0;
    auto check = [&](const char* what, double got, double want, double tol) {
        const bool ok = std::abs(got - want) <= tol;
        std::printf("[%s] %-10s got %.12g want %.12g %s\n", name, what, got, want, ok ? "OK" : "FAIL");
        if (!ok) ++fails;
    };
    auto test = [&](linear_regressor<double, D> reg, double tol) {
        reg.fit(x, y);
        check("w0", reg.coef().at({0}), 3.0, tol);
        check("w1", reg.coef().at({1}), -2.0, tol);
        check("b", reg.intercept(), 5.0, tol);
        const auto p = reg.predict(x_new);
        check("pred0", p.at({0}), 8.0, tol);
        check("pred1", p.at({1}), 3.0, tol);
    };

    test(linear_regressor<double, D>{}, 1e-9);
    test(linear_regressor<double, D>{{.solver = linear_regressor_solver::gradient_descent,
                                      .learning_rate = 0.05, .epochs = 500}}, 1e-6);
    return fails;
}

int main() {
    const int fails = run<device::kind::cpu>("cpu") + run<device::kind::opencl>("opencl");
    std::printf("%s\n", fails == 0 ? "PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}
