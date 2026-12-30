#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/classification/extra_trees_classifier.hpp>
#include <cognitive_learn/classification/gradient_boosting_classifier.hpp>
#include <cognitive_learn/regression/extra_trees_regressor.hpp>
#include <cognitive_learn/regression/gradient_boosting_regressor.hpp>

using namespace cognitive;
namespace reg = cognitive::learn::regression;
namespace cls = cognitive::learn::classification;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    // three bands of x0, x1 is noise
    std::vector<T> xs, ys, labels;
    for (int i = 0; i < 90; ++i) {
        xs.push_back(T(i));
        xs.push_back(T((i * 37) % 11));
        ys.push_back(T(i / 30) * T(10));
        labels.push_back(T(i / 30));
    }
    const ten x = ten::from_flat({90, 2}, xs);
    const ten y = ten::from_flat({90}, ys);
    const ten c = ten::from_flat({90}, labels);
    const ten q = ten::from_flat({3, 2}, std::vector<T>{T(5), T(3), T(45), T(3), T(85), T(3)});

    reg::gradient_boosting_regressor<T, D> boost;
    reg::extra_trees_regressor<T, D> one({.n_trees = 30, .n_jobs = 1}), many({.n_trees = 30, .n_jobs = 4});
    THROWS(boost.predict(q), std::logic_error);
    THROWS(one.predict(q), std::logic_error);
    boost.fit(x, y);
    one.fit(x, y);
    many.fit(x, y);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(std::abs(boost.predict(q).at({i}) - T(10 * i)) < T(0.01));
        CHECK(std::abs(one.predict(q).at({i}) - T(10 * i)) < T(1));
        CHECK(one.predict(q).at({i}) == many.predict(q).at({i}));
    }

    cls::gradient_boosting_classifier<T, D> gb;
    cls::extra_trees_classifier<T, D> et({.n_trees = 30});
    THROWS(gb.predict(q), std::logic_error);
    gb.fit(x, c);
    et.fit(x, c);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(gb.predict(q).at({i}) == T(i));
        CHECK(et.predict(q).at({i}) == T(i));
        CHECK(gb.predict_proba(q).at({i, i}) > T(0.99));
    }

    // two classes, with subsampling
    std::vector<T> two;
    for (int i = 0; i < 90; ++i) two.push_back(T(i >= 45));
    cls::gradient_boosting_classifier<T, D> binary({.subsample = 0.7});
    binary.fit(x, ten::from_flat({90}, two));
    CHECK(binary.class_count() == 2);
    CHECK(binary.predict(q).at({0}) == T(0) && binary.predict(q).at({2}) == T(1));

    THROWS(gb.fit(x, ten::zeros({90})), std::invalid_argument);
    THROWS(gb.predict(y), std::invalid_argument);
    THROWS((reg::gradient_boosting_regressor<T, D>{{.n_estimators = 0}}), std::invalid_argument);
    THROWS((reg::gradient_boosting_regressor<T, D>{{.learning_rate = 0}}), std::invalid_argument);
    THROWS((cls::gradient_boosting_classifier<T, D>{{.subsample = 1.5}}), std::invalid_argument);
    THROWS((reg::extra_trees_regressor<T, D>{{.n_trees = 0}}), std::invalid_argument);
    THROWS((cls::extra_trees_classifier<T, D>{{.n_trees = 0}}), std::invalid_argument);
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
