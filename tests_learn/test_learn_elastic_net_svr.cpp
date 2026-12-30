#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/regression/elastic_net_regressor.hpp>
#include <cognitive_learn/regression/svr_regressor.hpp>

using namespace cognitive;
using namespace cognitive::learn::regression;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    std::vector<T> xs, ys;
    for (int i = 0; i < 40; ++i) {
        const T v = T(i - 20) / T(10);
        xs.push_back(v);
        ys.push_back(T(2) * v + T(1));
    }
    const ten x = ten::from_flat({40, 1}, xs);
    const ten y = ten::from_flat({40}, ys);

    // without a penalty the line is exact; with one the weight shrinks
    elastic_net_regressor<T, D> plain({.alpha = T(0), .tol = T(1e-7)}), shrunk;
    THROWS(plain.predict(x), std::logic_error);
    plain.fit(x, y);
    shrunk.fit(x, y);
    CHECK(std::abs(plain.coef().at({0}) - T(2)) < T(1e-4));
    CHECK(std::abs(plain.intercept() - T(1)) < T(1e-4));
    CHECK(shrunk.coef().at({0}) > T(0) && shrunk.coef().at({0}) < plain.coef().at({0}));

    for (const auto kernel : {svr_kernel::linear, svr_kernel::rbf, svr_kernel::polynomial}) {
        svr_regressor<T, D> svr({.kernel = kernel, .C = 100, .epsilon = 0.05, .coef0 = 1});
        THROWS(svr.predict(x), std::logic_error);
        svr.fit(x, y);
        CHECK(svr.support_count() > 0);
        const ten p = svr.predict(x);
        for (std::size_t i = 0; i < 40; ++i) CHECK(std::abs(p.at({i}) - y.at({i})) < T(0.1));
    }

    // every target inside the tube: no support vector
    svr_regressor<T, D> flat;
    flat.fit(x, ten::zeros({40}));
    CHECK(flat.support_count() == 0 && flat.predict(x).at({0}) == T(0));

    THROWS((svr_regressor<T, D>{{.C = 0}}), std::invalid_argument);
    THROWS((svr_regressor<T, D>{{.epsilon = -1}}), std::invalid_argument);
    THROWS((elastic_net_regressor<T, D>{{.l1_ratio = T(2)}}), std::invalid_argument);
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
