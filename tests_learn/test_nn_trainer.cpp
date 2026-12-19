#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/conv_nd.hpp>
#include <cognitive_learn/nn/layers/flatten.hpp>
#include <cognitive_learn/nn/layout.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/optimizer/is_optimizer.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <stdexcept>
#include <string>
#include <cmath>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using cognitive::tensor;
using cognitive::learn::nn::sample;
namespace nn = cognitive::learn::nn;
namespace learn = cognitive::learn;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

// Concept checks: rejections must be compile-time, and the real types must pass.
struct not_a_model { tensor<float> forward(const tensor<float>& x) { return x; } };
static_assert(!nn::trainable_model<not_a_model, float>, "model without collect_parameters must be rejected");
static_assert(!nn::loss_function<int, float>, "a non-callable loss must be rejected");
static_assert(!nn::optimizer_like<int, float>, "a non-optimizer must be rejected");
static_assert(cognitive::learn::optimizer::is_optimizer<learn::optimizer::sgd<float>>);
static_assert(nn::optimizer_like<learn::optimizer::sgd<float>, float>);
static_assert(nn::trainable_model<nn::sequential<float, nn::linear<float>, nn::relu<float>, nn::linear<float>, nn::softmax<float>>, float>);

int main() {
    // Toy problem: 2 features, 2 classes, class = (x0 > x1). Columns are samples.
    std::vector<sample<float>> data;
    for (int i = 0; i < 40; ++i) {
        float x0 = std::sin(i * 0.7f), x1 = std::cos(i * 1.3f);
        float cls = x0 > x1 ? 0.0f : 1.0f;
        data.push_back({tensor<float>::from_flat(cognitive::shape_t{2, 1}, std::vector<float>{x0, x1}),
                        tensor<float>::from_flat(cognitive::shape_t{2, 1}, std::vector<float>{1.0f - cls, cls})});
    }

    nn::sequential model{nn::linear<float>(2, 8), nn::relu<float>{}, nn::linear<float>(8, 2), nn::softmax<float>(0)};
    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return learn::loss::categorical_cross_entropy(p, t, learn::loss::reduction::mean, 0);   // classes are rows
    };
    learn::optimizer::sgd<float> opt(learn::optimizer::sgd_config<float>{0.5f, 0.0f});

    nn::trainer trainer(model, loss, opt);
    std::mt19937 rng{7};
    auto before = trainer.evaluate(data, 8);
    auto losses = trainer.fit(data, 200, 8, rng);
    auto after = trainer.evaluate(data, 8);

    CHECK(losses.size() == 200);
    CHECK(losses.back() < losses.front());
    CHECK(after.loss < before.loss);
    CHECK(after.accuracy >= 0.95);

    // predict agrees with the label for most samples
    int correct = 0;
    for (const auto& s : data) {
        int label = trainer.predict(s.input);
        int truth = s.target.at({1, 0}) > 0.5f ? 1 : 0;   // one-hot: class 1 sits in row 1
        if (label == truth) ++correct;
    }
    CHECK(correct >= 38);

    // update returns the loss of one batch and changes the parameters
    auto b = trainer.batch(data, std::vector<std::size_t>{0, 1, 2, 3}, 0, 4);
    CHECK(b.input.shape() == (cognitive::shape_t{2, 4}));
    CHECK(b.target.shape() == (cognitive::shape_t{2, 4}));
    double one = trainer.update(b);
    std::printf("batch loss after training: %.9g\n", one);
    CHECK(one >= 0.0 && std::isfinite(one));

    // a sample with the wrong shape is rejected with an error, not silently mixed in
    std::vector<sample<float>> bad = {data[0], {tensor<float>::from_flat(cognitive::shape_t{3, 1}, std::vector<float>{1, 2, 3}), data[0].target}};
    bool threw = false;
    try { trainer.batch(bad, std::vector<std::size_t>{0, 1}, 0, 2); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // ---- batch_first: a convolution model, samples {1, 6, 6} and targets {2} ----
    {
        // class 0: a bright vertical bar on the left half; class 1: on the right half
        std::vector<sample<float>> images;
        for (int i = 0; i < 24; ++i) {
            const int cls = i % 2;
            std::vector<float> px(36, 0.0f);
            for (int r = 0; r < 6; ++r) px[r * 6 + (cls == 0 ? 1 + (i / 2) % 2 : 4 - (i / 2) % 2)] = 1.0f;
            images.push_back({tensor<float>::from_flat(cognitive::shape_t{1, 6, 6}, px),
                              tensor<float>::from_flat(cognitive::shape_t{2}, std::vector<float>{cls == 0 ? 1.0f : 0.0f, cls == 0 ? 0.0f : 1.0f})});
        }

        nn::sequential cnn{nn::conv2d<float>(1, 4, 3), nn::relu<float>{}, nn::flatten<float>{},
                           nn::linear<float>(4 * 4 * 4, 2, nn::batch_layout::batch_first), nn::softmax<float>(-1)};
        auto row_loss = [](const tensor<float>& p, const tensor<float>& t) {
            return learn::loss::categorical_cross_entropy(p, t);   // classes are the last dimension
        };
        learn::optimizer::sgd<float> cnn_opt(learn::optimizer::sgd_config<float>{0.1f, 0.0f});
        nn::trainer cnn_trainer(cnn, row_loss, cnn_opt, nn::batch_layout::batch_first);
        CHECK(cnn_trainer.layout() == nn::batch_layout::batch_first);

        // batch: samples are stacked along a new first dimension
        auto cb = cnn_trainer.batch(images, std::vector<std::size_t>{0, 1, 2}, 0, 3);
        CHECK(cb.input.shape() == (cognitive::shape_t{3, 1, 6, 6}));
        CHECK(cb.target.shape() == (cognitive::shape_t{3, 2}));
        CHECK(cb.target.at({0, 0}) == 1.0f && cb.target.at({1, 1}) == 1.0f);

        // a sample with another shape is rejected
        std::vector<sample<float>> mixed = {images[0], {tensor<float>::from_flat(cognitive::shape_t{1, 5, 5}, std::vector<float>(25, 0.0f)), images[0].target}};
        bool mixed_threw = false;
        try { cnn_trainer.batch(mixed, std::vector<std::size_t>{0, 1}, 0, 2); } catch (const std::invalid_argument&) { mixed_threw = true; }
        CHECK(mixed_threw);

        std::mt19937 cnn_rng{3};
        auto cnn_before = cnn_trainer.evaluate(images, 8);
        auto cnn_losses = cnn_trainer.fit(images, 60, 8, cnn_rng);
        auto cnn_after = cnn_trainer.evaluate(images, 8);
        CHECK(cnn_losses.back() < cnn_losses.front());
        CHECK(cnn_after.loss < cnn_before.loss);
        CHECK(cnn_after.accuracy >= 0.95);

        int right = 0;
        for (const auto& s : images) {
            const int truth = s.target.at({1}) > 0.5f ? 1 : 0;
            if (cnn_trainer.predict(s.input) == truth) ++right;
        }
        CHECK(right >= 23);

        // batch_first also works for a plain feature vector {features}, with a batch-first linear model
        std::vector<sample<float>> vectors;
        for (int i = 0; i < 40; ++i) {
            const float x0 = std::sin(i * 0.7f), x1 = std::cos(i * 1.3f);
            const float cls = x0 > x1 ? 0.0f : 1.0f;
            vectors.push_back({tensor<float>::from_flat(cognitive::shape_t{2}, std::vector<float>{x0, x1}),
                               tensor<float>::from_flat(cognitive::shape_t{2}, std::vector<float>{1.0f - cls, cls})});
        }
        nn::sequential rows{nn::linear<float>(2, 8, nn::batch_layout::batch_first), nn::relu<float>{},
                            nn::linear<float>(8, 2, nn::batch_layout::batch_first), nn::softmax<float>(-1)};
        learn::optimizer::sgd<float> rows_opt(learn::optimizer::sgd_config<float>{0.5f, 0.0f});
        nn::trainer rows_trainer(rows, row_loss, rows_opt, nn::batch_layout::batch_first);
        std::mt19937 rows_rng{7};
        rows_trainer.fit(vectors, 200, 8, rows_rng);
        CHECK(rows_trainer.evaluate(vectors, 8).accuracy >= 0.95);
    }

    if (failures == 0) {
        std::printf("trainer checks passed: accuracy %.3f, loss %.4f -> %.4f\n", after.accuracy, before.loss, after.loss);
    } else {
        std::printf("%d check(s) failed\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
