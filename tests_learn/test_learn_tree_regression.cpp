#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/regression/random_forest_regressor.hpp>

using namespace cognitive;
using namespace cognitive::learn::regression;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    // step function: 1 for x < 50, 9 otherwise; the second feature is noise
    std::vector<T> xs, ys;
    for (int i = 0; i < 100; ++i) {
        xs.push_back(T(i));
        xs.push_back(T((i * 37) % 11));
        ys.push_back(i < 50 ? T(1) : T(9));
    }
    const ten x = ten::from_flat({100, 2}, xs);
    const ten y = ten::from_flat({100}, ys);
    const ten q = ten::from_flat({2, 2}, std::vector<T>{T(10), T(3), T(90), T(3)});

    decision_tree_regressor<T, D> tree;
    THROWS(tree.predict(q), std::logic_error);
    tree.fit(x, y);
    CHECK(tree.node_count() == 3);
    CHECK(tree.predict(q).at({0}) == T(1));
    CHECK(tree.predict(q).at({1}) == T(9));

    // no depth limit, distinct rows: the training data is reproduced
    std::vector<T> wave;
    for (int i = 0; i < 100; ++i) wave.push_back(std::sin(T(i) / T(10)));
    const ten w = ten::from_flat({100, 1}, wave);
    tree.fit(x, w);
    const ten fit = tree.predict(x);
    for (std::size_t i = 0; i < 100; ++i) CHECK(std::abs(fit.at({i}) - wave[i]) < T(1e-6));

    random_forest_regressor<T, D> a({.n_trees = 25}), b({.n_trees = 25});
    THROWS(a.predict(q), std::logic_error);
    a.fit(x, y);
    b.fit(x, y);
    const ten pa = a.predict(q), pb = b.predict(q);
    CHECK(std::abs(pa.at({0}) - T(1)) < T(0.5));
    CHECK(std::abs(pa.at({1}) - T(9)) < T(0.5));
    CHECK(pa.at({0}) == pb.at({0}) && pa.at({1}) == pb.at({1}));

    random_forest_regressor<T, D> sub({.n_trees = 25, .tree = {.max_features = 1}});
    sub.fit(x, y);
    CHECK(sub.predict(q).at({0}) < sub.predict(q).at({1}));

    // the number of threads does not change the forest
    random_forest_regressor<T, D> one({.n_trees = 25, .n_jobs = 1}), many({.n_trees = 25, .n_jobs = 4});
    one.fit(x, w);
    many.fit(x, w);
    const ten p1 = one.predict(x), p4 = many.predict(x);
    for (std::size_t i = 0; i < 100; ++i) CHECK(p1.at({i}) == p4.at({i}));

    THROWS(tree.fit(y, y), std::invalid_argument);
    THROWS(tree.fit(x, ten::from_flat({2}, std::vector<T>{T(1), T(2)})), std::invalid_argument);
    THROWS(tree.predict(w), std::invalid_argument);
    THROWS(a.predict(w), std::invalid_argument);
    THROWS((decision_tree_regressor<T, D>{{.min_samples_leaf = 0}}), std::invalid_argument);
    THROWS((random_forest_regressor<T, D>{{.n_trees = 0}}), std::invalid_argument);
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
