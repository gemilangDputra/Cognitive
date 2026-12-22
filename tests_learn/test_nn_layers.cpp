#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/flatten.hpp>
#include <cognitive_learn/nn/layout.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/sigmoid.hpp>
#include <cognitive_learn/nn/layers/tanh.hpp>
#include <cognitive_learn/nn/layers/gelu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cmath>
#include <cstdio>
#include <vector>
#include <concepts>
#include <stdexcept>

using cognitive::tensor;
namespace nn = cognitive::learn::nn;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
static bool is_near(float a, float b) { return std::fabs(a - b) < 1e-4f; }

int main() {
    // linear: shape, value, gradient
    nn::linear<float> fc(3, 2);
    auto params = fc.parameters();
    CHECK(params.size() == 2);
    tensor<float> x = tensor<float>::from_flat(cognitive::shape_t{3, 1}, std::vector<float>{1.0f, 2.0f, 3.0f});
    tensor<float> y = fc(x);
    CHECK(y.shape() == (cognitive::shape_t{2, 1}));
    for (int i = 0; i < 2; ++i) {
        float expect = params[1]->at({static_cast<std::size_t>(i), 0}) ;
        for (int j = 0; j < 3; ++j)
            expect += params[0]->at({static_cast<std::size_t>(i), static_cast<std::size_t>(j)}) * (j + 1.0f);
        CHECK(is_near(y.at({static_cast<std::size_t>(i), 0}), expect));
    }
    y.sum().backward();
    auto gw = params[0]->grad();
    auto gb = params[1]->grad();
    CHECK(gw.has_value() && gb.has_value());
    for (int i = 0; i < 2; ++i) {
        CHECK(is_near(gb->at({static_cast<std::size_t>(i), 0}), 1.0f));
        for (int j = 0; j < 3; ++j)
            CHECK(is_near(gw->at({static_cast<std::size_t>(i), static_cast<std::size_t>(j)}), j + 1.0f));
    }

    // stateless activations: shape kept, values match the functions
    tensor<float> v = tensor<float>::from_flat(cognitive::shape_t{4, 1}, std::vector<float>{-2.0f, -0.5f, 0.5f, 2.0f});
    auto r = nn::relu<float>{}(v);
    auto s = nn::sigmoid<float>{}(v);
    auto t = nn::tanh<float>{}(v);
    auto g = nn::gelu<float>{}(v);
    for (std::size_t i = 0; i < 4; ++i) {
        float a = v.at({i, 0});
        CHECK(is_near(r.at({i, 0}), a > 0 ? a : 0.0f));
        CHECK(is_near(s.at({i, 0}), 1.0f / (1.0f + std::exp(-a))));
        CHECK(is_near(t.at({i, 0}), std::tanh(a)));
        CHECK(is_near(g.at({i, 0}), 0.5f * a * (1.0f + std::erf(a / std::sqrt(2.0f)))));
    }
    CHECK(nn::relu<float>{}.parameters().empty());

    // softmax over dim 0 of {classes, batch}: each column sums to 1
    tensor<float> logits = tensor<float>::from_flat(cognitive::shape_t{3, 2}, std::vector<float>{1, 2, 3, 0, 0, 0});
    auto p = nn::softmax<float>(0)(logits);
    for (std::size_t c = 0; c < 2; ++c) {
        float sum = p.at({0, c}) + p.at({1, c}) + p.at({2, c});
        CHECK(is_near(sum, 1.0f));
    }
    CHECK(is_near(p.at({0, 1}), std::exp(2.0f) / (std::exp(2.0f) + 2.0f)));

    // sequential of these layers runs and collects the linear parameters only
    nn::sequential model{nn::linear<float>(3, 4), nn::relu<float>{}, nn::linear<float>(4, 2), nn::softmax<float>{}};
    CHECK(model.parameters().size() == 4);
    CHECK(model(x).shape() == (cognitive::shape_t{2, 1}));
    CHECK(model.num_parameters() == 26);            // (4*3 + 4) + (2*4 + 2)
    CHECK(decltype(model)::size() == 4);
    CHECK(model.layer<1>().parameters().empty());   // relu has no parameters
    CHECK(model.layer<0>().parameters().size() == 2);
    static_assert(std::same_as<typename decltype(model)::value_type, float>);

    // batch_first linear: x {batch, in} -> {batch, out}, y[n, o] = b[o] + sum_j W[o, j] * x[n, j]
    {
        nn::linear<float> row(3, 2, nn::batch_layout::batch_first);
        CHECK(nn::linear<float>(3, 2).layout() == nn::batch_layout::columns);
        CHECK(row.layout() == nn::batch_layout::batch_first);
        auto pr = row.parameters();
        CHECK(pr[0]->shape() == (cognitive::shape_t{2, 3}));
        CHECK(pr[1]->shape() == (cognitive::shape_t{2}));

        const std::vector<float> xv{1, 2, 3, 0, 1, 0, -1, 0.5f, 2, 3, 3, 3};
        tensor<float> xr = tensor<float>::from_flat(cognitive::shape_t{4, 3}, xv);
        tensor<float> yr = row(xr);
        CHECK(yr.shape() == (cognitive::shape_t{4, 2}));
        for (std::size_t n = 0; n < 4; ++n)
            for (std::size_t o = 0; o < 2; ++o) {
                float expect = pr[1]->at({o});
                for (std::size_t j = 0; j < 3; ++j) expect += pr[0]->at({o, j}) * xv[n * 3 + j];
                CHECK(is_near(yr.at({n, o}), expect));
            }

        // one sample without a batch dimension, and the gradient of the weight
        CHECK(row(tensor<float>::from_flat(cognitive::shape_t{3}, std::vector<float>{1, 2, 3})).shape() == (cognitive::shape_t{2}));
        yr.sum().backward();
        CHECK(pr[0]->grad().has_value() && pr[1]->grad().has_value());
        CHECK(is_near(pr[1]->grad()->at({0}), 4.0f));                   // d sum / d b = batch size

        // a wrong feature count is rejected
        bool threw = false;
        try { row(tensor<float>::from_flat(cognitive::shape_t{4, 5}, std::vector<float>(20, 1.0f))); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    // flatten keeps the batch and merges the rest; 2-d and 1-d pass through
    {
        tensor<float> x4 = tensor<float>::from_flat(cognitive::shape_t{2, 3, 2, 2}, std::vector<float>(24, 1.0f));
        CHECK(nn::flatten<float>{}(x4).shape() == (cognitive::shape_t{2, 12}));
        CHECK(nn::flatten<float>{}(tensor<float>::from_flat(cognitive::shape_t{2, 5}, std::vector<float>(10, 1.0f))).shape() == (cognitive::shape_t{2, 5}));
        CHECK(nn::flatten<float>{}.parameters().empty());
    }

    std::printf(failures == 0 ? "all layer checks passed\n" : "%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}