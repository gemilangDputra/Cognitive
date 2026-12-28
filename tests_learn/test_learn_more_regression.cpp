#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/regression/knn_regressor.hpp>
#include <cognitive_learn/regression/lasso_regressor.hpp>
#include <cognitive_learn/regression/ridge_regressor.hpp>

using namespace cognitive;
using namespace cognitive::learn::regression;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    const auto close = [](T a, T b) { return std::abs(a - b) <= T(1e-4); };

    // orthogonal grid, y = 3*x0 + 0.1*x1 + 5; sum x^2 = 50 per column, mean x^2 = 2
    std::vector<T> xs, ys;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            xs.push_back(T(i));
            xs.push_back(T(j));
            ys.push_back(T(3.0 * i + 0.1 * j + 5.0));
        }
    }
    const ten x = ten::from_flat({25, 2}, xs);
    const ten y = ten::from_flat({25}, ys);
    const ten bad = ten::from_flat({1, 2}, std::vector<T>{T(NAN), T(0)});

    ridge_regressor<T, D> ridge({.alpha = T(50)});
    THROWS(ridge.predict(x), std::logic_error);
    ridge.fit(x, y);
    CHECK(close(ridge.coef().at({0}), T(1.5)));    // 150 / (50 + 50)
    CHECK(close(ridge.coef().at({1}), T(0.05)));
    CHECK(close(ridge.intercept(), T(5)));
    THROWS(ridge.fit(bad, ten::from_flat({1}, std::vector<T>{T(1)})), std::invalid_argument);
    THROWS(ridge.predict(bad.reshape({2, 1})), std::invalid_argument);
    CHECK(close(ridge.coef().at({0}), T(1.5)));

    lasso_regressor<T, D> lasso({.alpha = T(0.5)});
    THROWS(lasso.coef(), std::logic_error);
    lasso.fit(x, y);
    CHECK(close(lasso.coef().at({0}), T(2.75)));   // (6 - 0.5) / 2
    CHECK(lasso.coef().at({1}) == T(0));           // 0.2 < alpha
    CHECK(close(lasso.intercept(), T(5)));
    CHECK(close(lasso.predict(x).at({0}), T(-0.5)));

    const ten line = ten::from_flat({4, 1}, std::vector<T>{T(0), T(1), T(3), T(10)});
    const ten values = ten::from_flat({4}, std::vector<T>{T(0), T(2), T(6), T(20)});
    const ten q = ten::from_flat({2, 1}, std::vector<T>{T(0.25), T(3)});

    knn_regressor<T, D> one({.n_neighbors = 1});
    THROWS(one.predict(q), std::logic_error);
    one.fit(line, values);
    CHECK(one.predict(q).at({0}) == T(0) && one.predict(q).at({1}) == T(6));

    knn_regressor<T, D> two({.n_neighbors = 2});
    two.fit(line, values);
    CHECK(close(two.predict(q).at({0}), T(1)));

    knn_regressor<T, D> weighted({.n_neighbors = 2, .weights = knn_weights::distance});
    weighted.fit(line, values);
    CHECK(close(weighted.predict(q).at({0}), T(0.5)));   // weights 4 and 4/3
    CHECK(weighted.predict(q).at({1}) == T(6));          // exact match

    knn_regressor<T, D> big({.n_neighbors = 5});
    THROWS(big.fit(line, values), std::invalid_argument);
    THROWS(one.predict(x), std::invalid_argument);
    THROWS((knn_regressor<T, D>{{.n_neighbors = 0}}), std::invalid_argument);
    THROWS((ridge_regressor<T, D>{{.alpha = T(-1)}}), std::invalid_argument);
    THROWS((lasso_regressor<T, D>{{.alpha = T(-1)}}), std::invalid_argument);
}

int main() {
    run<double, device::kind::cpu>();
    run<float, device::kind::cpu>();
#if COGNITIVE_HAS_OPENCL
    run<double, device::kind::opencl>();
#endif
    std::printf("%s\n", fails == 0 ? "PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}
