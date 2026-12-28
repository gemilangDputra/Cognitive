#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive_learn/classification/random_forest_classifier.hpp>

using namespace cognitive;
using namespace cognitive::learn::classification;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
#define THROWS(expr, type) do { bool ok = false; try { expr; } catch (const type&) { ok = true; } CHECK(ok); } while (0)

template<class T, device::kind D>
void run() {
    using ten = tensor<T, D>;
    // three bands of x0, x1 is noise
    std::vector<T> xs, ys;
    for (int i = 0; i < 90; ++i) {
        xs.push_back(T(i));
        xs.push_back(T((i * 37) % 11));
        ys.push_back(T(i / 30));
    }
    const ten x = ten::from_flat({90, 2}, xs);
    const ten y = ten::from_flat({90}, ys);
    const ten q = ten::from_flat({3, 2}, std::vector<T>{T(5), T(3), T(45), T(3), T(85), T(3)});

    for (const auto criterion : {split_criterion::gini, split_criterion::entropy}) {
        decision_tree_classifier<T, D> tree({.criterion = criterion});
        THROWS(tree.predict(q), std::logic_error);
        tree.fit(x, y);
        CHECK(tree.class_count() == 3 && tree.node_count() == 5);
        const ten p = tree.predict(q), proba = tree.predict_proba(q);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(p.at({i}) == T(i));
            CHECK(proba.at({i, i}) == T(1));
        }
    }

    // XOR: the first split gains nothing, the second separates the classes
    const ten a = ten::from_flat({4, 2}, std::vector<T>{T(0), T(0), T(0), T(1), T(1), T(0), T(1), T(1)});
    const ten b = ten::from_flat({4}, std::vector<T>{T(0), T(1), T(1), T(0)});
    decision_tree_classifier<T, D> tree;
    tree.fit(a, b);
    for (std::size_t i = 0; i < 4; ++i) CHECK(tree.predict(a).at({i}) == b.at({i}));

    random_forest_classifier<T, D> one({.n_trees = 30, .n_jobs = 1}), many({.n_trees = 30, .n_jobs = 4});
    THROWS(one.predict(q), std::logic_error);
    one.fit(x, y);
    many.fit(x, y);
    const ten p1 = one.predict_proba(q), p4 = many.predict_proba(q), labels = one.predict(q);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(labels.at({i}) == T(i));
        T total = T(0);
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK(p1.at({i, c}) == p4.at({i, c}));
            total += p1.at({i, c});
        }
        CHECK(std::abs(total - T(1)) < T(1e-5));
    }

    const ten two = ten::from_flat({2, 2}, std::vector<T>{T(0), T(0), T(1), T(1)});
    THROWS(tree.fit(two, ten::from_flat({2}, std::vector<T>{T(0), T(0.5)})), std::invalid_argument);
    THROWS(tree.fit(two, ten::from_flat({2}, std::vector<T>{T(0), T(-1)})), std::invalid_argument);
    THROWS(tree.fit(two, ten::from_flat({2}, std::vector<T>{T(0), T(2000000)})), std::out_of_range);
    THROWS(tree.predict(y), std::invalid_argument);
    THROWS(one.predict(y), std::invalid_argument);
    THROWS((random_forest_classifier<T, D>{{.n_trees = 0}}), std::invalid_argument);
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
