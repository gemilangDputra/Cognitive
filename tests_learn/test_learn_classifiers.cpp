#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/classification/gaussian_nb_classifier.hpp>
#include <cognitive_learn/classification/knn_classifier.hpp>
#include <cognitive_learn/classification/logistic_regression.hpp>

using namespace cognitive;
using namespace cognitive::learn::classification;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

/// Fits three separated groups and checks labels and probabilities.
template<class Model, class Ten>
void check_groups(Model& model, const Ten& x, const Ten& y, const Ten& q) {
    using T = std::remove_cvref_t<decltype(q.at({0, 0}))>;
    THROWS(model.predict(q), std::logic_error);
    model.fit(x, y);
    CHECK(model.class_count() == 3);
    const auto labels = model.predict(q);
    const auto proba = model.predict_proba(q);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(labels.at({i}) == T(i));
        T total = T(0);
        for (std::size_t c = 0; c < 3; ++c) total += proba.at({i, c});
        CHECK(std::abs(total - T(1)) < T(1e-5));
    }
    THROWS(model.predict(y), std::invalid_argument);
}

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    std::vector<T> xs, ys;
    const T centres[3][2] = {{T(0), T(0)}, {T(4), T(0)}, {T(0), T(4)}};
    for (int i = 0; i < 60; ++i) {
        xs.push_back(centres[i % 3][0] + T((i * 7) % 5) / T(10));
        xs.push_back(centres[i % 3][1] + T((i * 11) % 7) / T(10));
        ys.push_back(T(i % 3));
    }
    const ten x = ten::from_flat({60, 2}, xs);
    const ten y = ten::from_flat({60}, ys);
    const ten q = ten::from_flat({3, 2}, std::vector<T>{T(0.2), T(0.3), T(4.2), T(0.3), T(0.2), T(4.3)});

    logistic_regression<T, D> logistic({.max_iter = 500});
    knn_classifier<T, D> knn;
    gaussian_nb_classifier<T, D> bayes;
    check_groups(logistic, x, y, q);
    check_groups(knn, x, y, q);
    check_groups(bayes, x, y, q);
    CHECK(logistic.coef().shape()[0] == 3 && logistic.intercept().shape()[0] == 3);

    // a class index without samples has probability 0
    const ten gap = ten::from_flat({4, 1}, std::vector<T>{T(0), T(1), T(5), T(6)});
    const ten gap_y = ten::from_flat({4}, std::vector<T>{T(0), T(0), T(2), T(2)});
    bayes.fit(gap, gap_y);
    CHECK(bayes.predict_proba(gap).at({0, 1}) == T(0));
    CHECK(bayes.predict(gap).at({3}) == T(2));

    logistic.fit(gap, ten::from_flat({4}, std::vector<T>{T(0), T(0), T(1), T(1)}));
    CHECK(logistic.coef().shape()[0] == 1 && logistic.predict(gap).at({3}) == T(1));

    THROWS(logistic.fit(gap, ten::zeros({4})), std::invalid_argument);
    THROWS((logistic_regression<T, D>{{.C = 0}}), std::invalid_argument);
    THROWS((knn_classifier<T, D>{{.n_neighbors = 0}}), std::invalid_argument);
    THROWS(knn.fit(gap, gap_y), std::invalid_argument);
    THROWS((gaussian_nb_classifier<T, D>{{.var_smoothing = -1}}), std::invalid_argument);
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
