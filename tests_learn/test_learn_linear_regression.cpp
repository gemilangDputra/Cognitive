#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/regression/linear_regressor.hpp>

using namespace cognitive;
using namespace cognitive::learn::regression;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run(T tol) {
    using ten = tensor<T, D>;
    using model = linear_regressor<T, D>;
    const auto near_to = [&](T got, T want) { return std::abs(got - want) <= tol; };

    // y = 3*x0 - 2*x1 + 5 on a centred grid, z is the same without the intercept
    std::vector<T> xs, ys, zs;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            xs.push_back(T(i));
            xs.push_back(T(j));
            ys.push_back(T(3 * i - 2 * j + 5));
            zs.push_back(T(3 * i - 2 * j));
        }
    }
    const ten x = ten::from_flat({25, 2}, xs);
    const ten y = ten::from_flat({25}, ys);
    const ten z = ten::from_flat({25}, zs);
    const ten q = ten::from_flat({2, 2}, std::vector<T>{T(1), T(0), T(0), T(1)});

    const linear_regressor_options<T> gd_options{
        .solver = linear_regressor_solver::gradient_descent, .learning_rate = T(0.1), .epochs = 200};

    for (const auto& options : {linear_regressor_options<T>{}, gd_options}) {
        model reg(options);
        CHECK(!reg.fitted());
        THROWS(reg.predict(q), std::logic_error);
        THROWS(reg.coef(), std::logic_error);

        reg.fit(x, y);
        CHECK(reg.fitted());
        CHECK(near_to(reg.coef().at({0}), T(3)));
        CHECK(near_to(reg.coef().at({1}), T(-2)));
        CHECK(near_to(reg.intercept(), T(5)));
        CHECK(near_to(reg.predict(q).at({0}), T(8)));
        CHECK(near_to(reg.predict(q).at({1}), T(3)));

        // a second fit replaces the first
        reg.fit(x, z);
        CHECK(near_to(reg.intercept(), T(0)));

        // y as (samples, 1)
        reg.fit(x, ten::from_flat({25, 1}, ys));
        CHECK(near_to(reg.intercept(), T(5)));

        // rejected inputs leave the model as it was
        THROWS(reg.fit(y, y), std::invalid_argument);
        THROWS(reg.fit(x, ten::from_flat({2}, std::vector<T>{T(1), T(2)})), std::invalid_argument);
        THROWS(reg.fit(x, ten::from_flat({25, 2}, xs)), std::invalid_argument);
        CHECK(near_to(reg.intercept(), T(5)));

        THROWS(reg.predict(y), std::invalid_argument);
        THROWS(reg.predict(ten::from_flat({1, 3}, std::vector<T>{T(1), T(2), T(3)})), std::invalid_argument);
    }

    model closed;
    closed.fit(x, y);
    CHECK(!closed.loss_history().has_value());

    model gd(gd_options);
    gd.fit(x, y);
    CHECK(gd.loss_history().has_value() && gd.loss_history()->size() == 200);
    CHECK(gd.loss_history()->back() < gd.loss_history()->front());

    model origin({.fit_intercept = false});
    origin.fit(x, z);
    CHECK(origin.intercept() == T(0));
    CHECK(near_to(origin.coef().at({0}), T(3)));

    THROWS((model{{.solver = linear_regressor_solver::gradient_descent, .learning_rate = T(0)}}),
           std::invalid_argument);
}

int main() {
    run<double, device::kind::cpu>(1e-8);
    run<float, device::kind::cpu>(1e-4f);
#if COGNITIVE_HAS_OPENCL
    run<double, device::kind::opencl>(1e-8);
#endif
    std::printf("%s\n", fails == 0 ? "PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}
