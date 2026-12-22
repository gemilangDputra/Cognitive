// Checks for the loss functions: values by hand in both layouts, and the error for an unknown reduction.
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/loss/mse.hpp>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive/tensor/tensor.hpp>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using cognitive::tensor;
namespace loss = cognitive::learn::loss;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
static bool is_near(double a, double b) { return std::fabs(a - b) < 1e-4; }

int main() {
    // Two samples, three classes. Per sample: -log p[true class]: 0.3567 and 0.5108, mean 0.4338.
    auto p_rows = tensor<float>::from_flat(cognitive::shape_t{2, 3}, std::vector<float>{0.7f, 0.2f, 0.1f, 0.1f, 0.3f, 0.6f});
    auto t_rows = tensor<float>::from_flat(cognitive::shape_t{2, 3}, std::vector<float>{1, 0, 0, 0, 0, 1});
    CHECK(is_near(loss::categorical_cross_entropy(p_rows, t_rows).item(), 0.4338));

    // The same samples as columns {classes, batch}: the class dimension is 0.
    auto p_cols = tensor<float>::from_flat(cognitive::shape_t{3, 2}, std::vector<float>{0.7f, 0.1f, 0.2f, 0.3f, 0.1f, 0.6f});
    auto t_cols = tensor<float>::from_flat(cognitive::shape_t{3, 2}, std::vector<float>{1, 0, 0, 0, 0, 1});
    CHECK(is_near(loss::categorical_cross_entropy(p_cols, t_cols, loss::reduction::mean, 0).item(), 0.4338));

    // reduction::none keeps one value per sample.
    auto per_sample = loss::categorical_cross_entropy(p_cols, t_cols, loss::reduction::none, 0);
    CHECK(per_sample.shape() == (cognitive::shape_t{2}));
    CHECK(is_near(per_sample.at({0}), 0.3567));
    CHECK(is_near(per_sample.at({1}), 0.5108));

    // An unknown reduction is reported through the log codes, which throw std::invalid_argument.
    bool threw = false;
    try { loss::mse(p_rows, p_rows, static_cast<loss::reduction>(99)); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    if (failures == 0) std::printf("loss checks passed\n");
    else std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
