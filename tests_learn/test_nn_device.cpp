// nn layers, containers and the trainer on OpenCL against the same on the CPU. Skips when there is no device.
#include <cognitive_learn/loss/mse.hpp>
#include <cognitive_learn/nn/containers/residual.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/attention.hpp>
#include <cognitive_learn/nn/layers/avg_pool.hpp>
#include <cognitive_learn/nn/layers/batch_norm.hpp>
#include <cognitive_learn/nn/layers/conv_nd.hpp>
#include <cognitive_learn/nn/layers/dropout.hpp>
#include <cognitive_learn/nn/layers/embedding.hpp>
#include <cognitive_learn/nn/layers/flatten.hpp>
#include <cognitive_learn/nn/layers/gelu.hpp>
#include <cognitive_learn/nn/layers/global_avg_pool.hpp>
#include <cognitive_learn/nn/layers/layer_norm.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/max_pool.hpp>
#include <cognitive_learn/nn/layers/positional_encoding.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/rnn.hpp>
#include <cognitive_learn/nn/layers/sigmoid.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/layers/tanh.hpp>
#include <cognitive_learn/nn/layers/transformer.hpp>
#include <cognitive_learn/nn/layers/transposed_conv.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "check.hpp"

namespace c = cognitive;
namespace nn = cognitive::learn::nn;
namespace opt = cognitive::learn::optimizer;
namespace loss = cognitive::learn::loss;
using B = cognitive::backend::automatic;
constexpr auto cpu = c::device::kind::cpu;
constexpr auto cl = c::device::kind::opencl;
using H = c::tensor<float>;

static H values(const c::shape_t& shape) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i * 7 + 1) * 0.61f);
    return H::from_flat(shape, v);
}

static bool same(const H& gpu, const H& want, float tolerance = 1e-3f) {
    if (gpu.shape() != want.shape()) return false;
    const H x = gpu.copy().flatten(), y = want.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!(std::abs(x.at({i}) - y.at({i})) <= tolerance * (1.0f + std::abs(y.at({i}))))) return false;
    }
    return true;
}

// Builds the layer on both devices from one seed, then compares the output and every parameter gradient.
template<class Make>
static void compare(const char* name, Make make, const c::shape_t& shape) {
    c::random::seed(11);
    auto h = make.template operator()<cpu>();
    c::random::seed(11);
    auto g = make.template operator()<cl>();
    const H x = values(shape);
    const H hy = h.forward(x);
    const auto gy = g.forward(x.template to<cl>());
    bool ok = same(gy.detach().to_host(), hy.detach());
    const auto hp = h.parameters();
    const auto gp = g.parameters();
    ok = ok && hp.size() == gp.size();
    if (ok && !hp.empty()) {
        hy.sum().backward();
        gy.sum().backward();
        for (std::size_t i = 0; i < hp.size(); ++i) {
            ok = ok && hp[i]->grad().has_value() == gp[i]->grad().has_value();
            if (ok && hp[i]->grad()) ok = same(gp[i]->grad()->to_host(), *hp[i]->grad());
        }
    }
    if (!ok) std::printf("mismatch: %s\n", name);
    CHECK(ok);
}

#define LAYER(name, shape, ...) compare(name, []<c::device::kind V>() { return __VA_ARGS__; }, shape)

static void test_layers() {
    LAYER("linear", (c::shape_t{4, 3}), nn::linear<float, V>(4, 5));
    LAYER("linear batch_first", (c::shape_t{3, 4}), nn::linear<float, V>(4, 5, nn::batch_layout::batch_first));
    LAYER("relu", (c::shape_t{3, 4}), nn::relu<float, V>{});
    LAYER("gelu", (c::shape_t{3, 4}), nn::gelu<float, V>{});
    LAYER("sigmoid", (c::shape_t{3, 4}), nn::sigmoid<float, V>{});
    LAYER("tanh", (c::shape_t{3, 4}), nn::tanh<float, V>{});
    LAYER("softmax", (c::shape_t{3, 4}), nn::softmax<float, V>{});
    LAYER("dropout p=0", (c::shape_t{3, 4}), nn::dropout<float, V>(0.0));
    LAYER("flatten", (c::shape_t{2, 3, 4}), nn::flatten<float, V>{});
    LAYER("batch_norm", (c::shape_t{4, 3}), nn::batch_norm<float, V>(3, 1e-5, 0.1, true, nn::batch_layout::batch_first));
    LAYER("layer_norm", (c::shape_t{4, 3}), nn::layer_norm<float, V>(3, 1e-5, true, nn::batch_layout::batch_first));
    LAYER("layer_norm columns", (c::shape_t{3, 4}), nn::layer_norm<float, V>(3));
    LAYER("conv1d", (c::shape_t{2, 2, 6}), nn::conv1d<float, B, V>(2, 3, 3));
    LAYER("conv2d", (c::shape_t{2, 2, 5, 5}), nn::conv2d<float, B, V>(2, 3, 3));
    LAYER("conv3d", (c::shape_t{1, 2, 4, 4, 4}), nn::conv3d<float, B, V>(2, 3, 3));
    LAYER("transposed_conv1d", (c::shape_t{2, 2, 5}), nn::transposed_conv1d<float, B, V>(2, 3, 3));
    LAYER("transposed_conv2d", (c::shape_t{2, 2, 4, 4}), nn::transposed_conv2d<float, B, V>(2, 3, 3, 2, 1, 1));
    LAYER("transposed_conv3d", (c::shape_t{1, 2, 3, 3, 3}), nn::transposed_conv3d<float, B, V>(2, 3, 3));
    LAYER("pointwise_conv1d", (c::shape_t{2, 2, 5}), nn::pointwise_conv1d<float, B, V>(2, 3));
    LAYER("pointwise_conv2d", (c::shape_t{2, 2, 4, 4}), nn::pointwise_conv2d<float, B, V>(2, 3));
    LAYER("pointwise_conv3d", (c::shape_t{1, 2, 3, 3, 3}), nn::pointwise_conv3d<float, B, V>(2, 3));
    LAYER("max_pool1d", (c::shape_t{2, 2, 6}), nn::max_pool1d<float, B, V>(2));
    LAYER("max_pool2d", (c::shape_t{2, 2, 4, 4}), nn::max_pool2d<float, B, V>(2));
    LAYER("max_pool3d", (c::shape_t{1, 2, 4, 4, 4}), nn::max_pool3d<float, B, V>(2));
    LAYER("avg_pool1d", (c::shape_t{2, 2, 6}), nn::avg_pool1d<float, B, V>(2));
    LAYER("avg_pool2d", (c::shape_t{2, 2, 4, 4}), nn::avg_pool2d<float, B, V>(2));
    LAYER("avg_pool3d", (c::shape_t{1, 2, 4, 4, 4}), nn::avg_pool3d<float, B, V>(2));
    LAYER("global_avg_pool", (c::shape_t{2, 3, 4, 4}), nn::global_avg_pool<float, V>{});
    LAYER("positional_encoding", (c::shape_t{2, 3, 4}), nn::positional_encoding<float, V>{});
    LAYER("rotary_embedding", (c::shape_t{2, 3, 4}), nn::rotary_embedding<float, V>{});
    LAYER("rnn", (c::shape_t{2, 3, 4}), nn::rnn<float, B, V>(4, 3));
    LAYER("lstm", (c::shape_t{2, 3, 4}), nn::lstm<float, B, V>(4, 3, {.num_layers = 2, .bidirectional = true}));
    LAYER("gru", (c::shape_t{2, 3, 4}), nn::gru<float, B, V>(4, 3));
    LAYER("self_attention", (c::shape_t{2, 3, 4}), nn::self_attention<float, B, V>(4, 2));
    LAYER("encoder", (c::shape_t{2, 3, 4}), nn::transformer_encoder<float, B, V>(2, 4, 8, {.num_heads = 2, .dropout = 0.0}));
    LAYER("residual", (c::shape_t{4, 3}), nn::residual{nn::linear<float, V>(4, 4), nn::relu<float, V>{}});
    LAYER("projected residual", (c::shape_t{4, 3}),
          nn::residual{nn::shortcut{nn::linear<float, V>(4, 2)}, nn::linear<float, V>(4, 2)});
}

static void test_two_inputs() {
    const H x = values({2, 3, 4}), m = values({2, 5, 4});
    c::random::seed(3);
    nn::transformer_decoder<float> h(1, 4, 8, {{.num_heads = 2, .dropout = 0.0}});
    nn::cross_attention<float> hc(4, 2);
    c::random::seed(3);
    nn::transformer_decoder<float, B, cl> g(1, 4, 8, {{.num_heads = 2, .dropout = 0.0}});
    nn::cross_attention<float, B, cl> gc(4, 2);
    CHECK(same(g(x.to<cl>(), m.to<cl>()).detach().to_host(), h(x, m).detach()));
    CHECK(same(gc(x.to<cl>(), m.to<cl>()).detach().to_host(), hc(x, m).detach()));

    const H ids = H::from_flat({2, 2}, std::vector<float>{0, 3, 1, 2});
    c::random::seed(4);
    nn::embedding<float> he(5, 3, 0);
    c::random::seed(4);
    nn::embedding<float, cl> ge(5, 3, 0);
    CHECK(same(ge(ids.to<cl>()).detach().to_host(), he(ids).detach()));
    he(ids).sum().backward();
    ge(ids.to<cl>()).sum().backward();
    CHECK(same(ge.parameters()[0]->grad()->to_host(), *he.parameters()[0]->grad()));
}

template<c::device::kind V>
static std::vector<double> train(nn::batch_layout layout, double& accuracy, int& label) {
    c::random::seed(5);
    const bool columns = layout == nn::batch_layout::columns;
    std::vector<nn::sample<float>> data;
    for (int i = 0; i < 4; ++i) {
        const float a = static_cast<float>(i & 1), b = static_cast<float>(i >> 1);
        const float y = a != b ? 1.f : 0.f;
        data.push_back({H::from_flat(columns ? c::shape_t{2, 1} : c::shape_t{2}, std::vector<float>{a, b}),
                        H::from_flat(columns ? c::shape_t{2, 1} : c::shape_t{2}, std::vector<float>{1 - y, y})});
    }
    nn::sequential model{nn::linear<float, V>(2, 8, layout), nn::tanh<float, V>{}, nn::linear<float, V>(8, 2, layout)};
    static_assert(decltype(model)::device_kind == V);
    auto mse = [](const c::tensor<float, V>& p, const c::tensor<float, V>& t) { return loss::mse(p, t); };
    opt::sgd<float, V> sgd(opt::sgd_config<float>{0.2f, 0.9f});
    nn::trainer trainer(model, mse, sgd, layout);
    std::mt19937 rng{7};
    auto losses = trainer.fit(data, 60, 2, rng);
    accuracy = trainer.evaluate(data, 3).accuracy;
    label = trainer.predict(data[1].input);                       // host input
    CHECK_EQ(trainer.predict(data[1].input.template to<V>()), label);
    return losses;
}

static void test_training() {
    for (auto layout : {nn::batch_layout::columns, nn::batch_layout::batch_first}) {
        double ha = 0, ga = 0;
        int hl = -1, gl = -1;
        const auto h = train<cpu>(layout, ha, hl);
        const auto g = train<cl>(layout, ga, gl);
        CHECK(g.back() < g.front() * 0.5);
        CHECK(std::abs(g.back() - h.back()) <= 1e-3);
        CHECK(ha == ga);
        CHECK_EQ(gl, hl);
    }
}

int main() {
    try { (void)c::device::opencl::default_context(); }
    catch (const std::exception& e) { std::printf("no OpenCL device, skipped: %s\n", e.what()); return 77; }
    test_layers();
    test_two_inputs();
    test_training();
    return test::exit_code();
}
