// Functionals on OpenCL tensors against the same work on the CPU. Skips when there is no device.
#include <cognitive_learn/activation/gelu.hpp>
#include <cognitive_learn/activation/relu.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>
#include <cognitive_learn/activation/softmax.hpp>
#include <cognitive_learn/activation/tanh.hpp>
#include <cognitive_learn/functional/attention.hpp>
#include <cognitive_learn/functional/batch_norm.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/functional/embedding.hpp>
#include <cognitive_learn/functional/flatten.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>
#include <cognitive_learn/functional/positional.hpp>
#include <cognitive_learn/functional/transformer.hpp>
#include <cognitive_learn/functional/conv.hpp>
#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/functional/rnn.hpp>
#include <cognitive_learn/functional/transposed_conv.hpp>
#include <cognitive_learn/functional/unfold.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "check.hpp"

namespace c = cognitive;
namespace F = cognitive::learn::functional;
namespace A = cognitive::learn::activation;
constexpr auto cl = c::device::kind::opencl;
using H = c::tensor<float>;
using G = c::tensor<float, cl>;

static bool same(const G& gpu, const H& cpu, float tolerance = 2e-4f) {
    const H a = gpu.to_host();
    if (a.shape() != cpu.shape()) { std::printf("  shapes differ\n"); return false; }
    const H x = a.flatten(), y = cpu.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float u = x.at({i}), v = y.at({i});
        if (std::isnan(u) && std::isnan(v)) continue;
        if (!(u == v || std::abs(u - v) <= tolerance * (1.0f + std::abs(v)))) {
            std::printf("  element %zu: opencl %g, cpu %g\n", i, u, v);
            return false;
        }
    }
    return true;
}

// Deterministic values in about [-1, 1].
static H values(const c::shape_t& shape, int seed = 0) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i * 7 + seed * 13 + 1) * 0.61f);
    return H::from_flat(shape, v);
}

static H leaf(const H& x) { H y = x.copy(); y.set_requires_grad(true); return y; }
static G on_device(const H& x) { G y = x.to<cl>(); y.set_requires_grad(true); return y; }

// `f(inputs)` on both devices: the value, then the gradient of a weighted sum with respect to every input.
template<class Fn>
static void compare(const char* name, const std::vector<H>& inputs, Fn f) {
    std::vector<H> h;
    std::vector<G> g;
    for (const H& x : inputs) { h.push_back(leaf(x)); g.push_back(on_device(x)); }
    const H hy = f(h);
    const G gy = f(g);
    bool ok = same(gy.detach(), hy.detach());
    if (ok && hy.requires_grad()) {
        const H weight = values(hy.shape(), 5);
        (hy * weight).sum().backward();
        (gy * weight.to<cl>()).sum().backward();
        for (std::size_t i = 0; i < h.size(); ++i) {
            const bool has = h[i].grad().has_value();
            if (has != g[i].grad().has_value() || (has && !same(*g[i].grad(), *h[i].grad()))) {
                std::printf("  gradient of input %zu\n", i);
                ok = false;
            }
        }
    }
    if (!ok) std::printf("  in %s\n", name);
    CHECK(ok);
}

static void test_activations() {
    const H x = H::from_flat({2, 4}, std::vector<float>{-3.f, -1.f, -0.0f, 0.f, 0.5f, 1.f, 2.f, 30.f});
    compare("relu", {x}, [](auto& v) { return A::relu(v[0]); });
    compare("sigmoid", {x}, [](auto& v) { return A::sigmoid(v[0]); });
    compare("tanh", {x}, [](auto& v) { return A::tanh(v[0]); });
    compare("gelu", {x}, [](auto& v) { return A::gelu(v[0]); });
    for (const std::ptrdiff_t dim : {0, 1, -1}) {
        compare("softmax", {values({3, 4})}, [dim](auto& v) { return A::softmax(v[0], dim); });
    }
    compare("flatten", {values({2, 3, 4})}, [](auto& v) { return F::flatten(v[0], 1); });
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const H odd = H::from_flat({3}, std::vector<float>{nan, 1.f, -1.f});
    CHECK(same(A::relu(odd.to<cl>()), A::relu(odd)));
}

static void test_dropout() {
    const G x = G::ones({200, 200});
    CHECK(same(F::dropout(x, 0.5, false), H::ones({200, 200})));
    const float mean = F::dropout(x, 0.25, true).mean().item();
    CHECK(std::abs(mean - 1.0f) < 0.02f);
    CHECK(F::dropout(x, 1.0, true).sum().item() == 0.0f);
}

static void test_embedding() {
    const H w = values({5, 3});
    const auto ids = c::tensor<std::int32_t>::from_flat({2, 3}, std::vector<std::int32_t>{0, 4, 1, 1, 1, 2});
    const auto gids = ids.to<cl>();
    const auto pick = [&](const std::optional<std::size_t> padding) {
        compare("embedding", {w}, [&](auto& v) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(v[0])>, H>) return F::embedding(ids, v[0], padding);
            else return F::embedding(gids, v[0], padding);
        });
    };
    pick(std::nullopt);
    pick(1);   // repeated rows accumulate, the padding row gets nothing
    const H float_ids = H::from_flat({2}, std::vector<float>{2.f, 3.f});
    CHECK(same(F::embedding(float_ids.to<cl>(), w.to<cl>()), F::embedding(float_ids, w)));

    for (const float bad : {5.f, -1.f, 1.5f}) {
        const G b = H::from_flat({2}, std::vector<float>{0.f, bad}).to<cl>();
        if constexpr (cognitive::learn::config::device_checks) {
            bool threw = false;
            try { (void)F::embedding(b, w.to<cl>()); }
            catch (const std::exception&) { threw = true; }
            CHECK(threw);
        } else {
            CHECK(std::isnan(F::embedding(b, w.to<cl>()).sum().item()));
        }
    }
}

static void test_norms() {
    compare("layer_norm", {values({2, 3, 4})}, [](auto& v) { return F::layer_norm(v[0], c::shape_t{4}); });
    compare("layer_norm weights", {values({2, 3, 4}), values({3, 4}, 1), values({3, 4}, 2)},
            [](auto& v) { return F::layer_norm(v[0], c::shape_t{3, 4}, v[1], v[2]); });

    for (const bool training : {true, false}) {
        H mean = H::zeros({3}), var = H::ones({3});
        G gmean = mean.to<cl>(), gvar = var.to<cl>();
        compare("batch_norm", {values({4, 3, 2}), values({3}, 1), values({3}, 2)}, [&](auto& v) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(v[0])>, H>)
                return F::batch_norm(v[0], mean, var, v[1], v[2], training);
            else return F::batch_norm(v[0], gmean, gvar, v[1], v[2], training);
        });
        CHECK(same(gmean, mean));
        CHECK(same(gvar, var));
    }
}

// The unweighted forms, and calls that spell the template argument and pass `nullptr`.
static void test_overloads() {
    H mean = H::zeros({3}), var = H::ones({3});
    G gmean = mean.to<cl>(), gvar = var.to<cl>();
    const H x = values({4, 3});
    CHECK(same(F::batch_norm(x.to<cl>(), gmean, gvar, true), F::batch_norm(x, mean, var, true)));
    CHECK(same(F::batch_norm<float>(x.to<cl>(), gmean, gvar, false), F::batch_norm<float>(x, mean, var, false)));
    const H s = values({4, 4});
    const F::attention_weights<float> w{s, s, s, s};
    const auto y = F::multi_head_attention<c::backend::automatic, float>(s, s, s, 2, w, {}, nullptr);
    CHECK(y.size() == s.size());
}

static void test_positional() {
    compare("positional_encoding", {values({2, 7, 6})}, [](auto& v) { return F::positional_encoding(v[0], 3); });
    compare("positional_encoding odd", {values({5, 5})}, [](auto& v) { return F::positional_encoding(v[0]); });
    CHECK(same(F::positional_table<float, cl>(20, 8), F::positional_table<float>(20, 8)));
    compare("rotary", {values({2, 5, 6})}, [](auto& v) { return F::rotary_embedding(v[0], 2); });
}

static void test_attention() {
    for (const bool causal : {false, true}) {
        compare("attention", {values({2, 4, 3}), values({2, 4, 3}, 1), values({2, 4, 5}, 2)}, [causal](auto& v) {
            F::attention_options o;
            o.causal = causal;
            return F::scaled_dot_product_attention(v[0], v[1], v[2], o);
        });
    }
    compare("attention mask", {values({4, 3}), values({6, 3}, 1), values({6, 5}, 2), values({4, 6}, 3)},
            [](auto& v) { return F::scaled_dot_product_attention(v[0], v[1], v[2], v[3]); });
}

template<c::device::kind D, class Tensor>
static F::transformer_decoder_weights<float, D> decoder_weights(const std::vector<Tensor>& v, std::size_t at) {
    const auto attention = [&](std::size_t a) {
        return F::attention_weights<float, D>{v[a], v[a + 1], v[a + 2], v[a + 3], v[a + 4], v[a + 5]};
    };
    const std::size_t f = at + 12, n = f + 4;
    return {attention(at), attention(at + 6), {v[f], v[f + 1], v[f + 2], v[f + 3]},
            {v[n], v[n + 1]}, {v[n + 2], v[n + 3]}, {v[n + 4], v[n + 5]}};
}

static void test_transformer() {
    std::vector<H> in{values({2, 3, 4}), values({2, 5, 4}, 1)};   // target, memory
    int seed = 2;
    for (int a = 0; a < 2; ++a) {
        for (int m = 0; m < 4; ++m) in.push_back(values({4, 4}, seed++));
        in.push_back(values({4}, seed++));
        in.push_back(values({4}, seed++));
    }
    for (const c::shape_t& s : {c::shape_t{6, 4}, c::shape_t{6}, c::shape_t{4, 6}, c::shape_t{4}}) in.push_back(values(s, seed++));
    for (int n = 0; n < 6; ++n) in.push_back(values({4}, seed++));

    for (const bool variant : {false, true}) {
        compare("transformer decoder", in, [variant](auto& v) {
            using V = std::remove_cvref_t<decltype(v[0])>;
            constexpr auto D = std::is_same_v<V, H> ? c::device::kind::cpu : cl;
            const auto w = decoder_weights<D>(v, 2);
            F::transformer_decoder_options o;
            o.num_heads = 2;
            o.norm_first = variant;
            o.rotary = variant;
            o.activation = variant ? F::feed_forward_activation::gelu : F::feed_forward_activation::relu;
            return F::transformer_decoder_layer(v[0], v[1], w, o);
        });
    }
}

static void test_conv() {
    const H x = values({2, 4, 5, 6}), w = values({6, 2, 3, 2}, 1), b = values({6}, 2);
    cognitive::conv2d_options o;
    o.stride = {2, 1}; o.padding = {1, 1}; o.dilation = {1, 2}; o.groups = 2;
    compare("conv2d", {x, w, b}, [o](auto& v) { return F::conv2d(v[0], v[1], v[2], o); });
    compare("conv1d", {values({3, 7}), values({2, 3, 3}, 1)}, [](auto& v) { return F::conv1d(v[0], v[1], 2, 1); });
    compare("conv3d", {values({1, 2, 3, 4, 3}), values({2, 2, 2, 2, 2}, 1)}, [](auto& v) { return F::conv3d(v[0], v[1]); });
    compare("transposed_conv2d", {values({2, 4, 3, 3}), values({4, 3, 3, 3}, 1), values({6}, 2)},
            [](auto& v) { return F::transposed_conv2d(v[0], v[1], v[2], 2, 1, 1, 1, 2); });
    compare("pointwise_conv2d", {x, values({3, 4}, 1)}, [](auto& v) { return F::pointwise_conv2d(v[0], v[1]); });
}

static void test_pooling() {
    const H x = values({2, 3, 5, 7});
    compare("max_pool2d", {x}, [](auto& v) { return F::max_pool2d(v[0], 3, 2, 1, 1, true); });
    compare("max_pool2d dilated", {x}, [](auto& v) { return F::max_pool2d(v[0], 2, 1, 0, 2); });
    compare("avg_pool2d", {x}, [](auto& v) { return F::avg_pool2d(v[0], 3, 2, 1, true, true); });
    compare("avg_pool2d excl", {x}, [](auto& v) { return F::avg_pool2d(v[0], 3, 2, 1, true, false); });
    compare("max_pool1d ties", {H::zeros({1, 1, 6})}, [](auto& v) { return F::max_pool1d(v[0], 3); });
    compare("max_pool3d", {values({3, 3, 4, 4})}, [](auto& v) { return F::max_pool3d(v[0], 2); });
    compare("global_avg_pool", {x}, [](auto& v) { return F::global_avg_pool(v[0]); });
}

static void test_unfold() {
    compare("unfold", {values({2, 3, 5, 4})}, [](auto& v) { return F::unfold(v[0], 3, 2, 1); });
    compare("fold", {values({2, 12, 20})}, [](auto& v) { return F::fold(v[0], {3, 4}, 2, 1, 1); });
}

static void test_rnn() {
    for (const std::size_t gates : {1u, 3u, 4u}) {
        const H x = values({2, 4, 3});
        std::vector<H> in{x};
        for (int k = 0; k < 4; ++k) {   // two layers, two directions
            in.push_back(values({gates * 5, k < 2 ? 3u : 10u}, k + 1));
            in.push_back(values({gates * 5, 5}, k + 5));
            in.push_back(values({gates * 5}, k + 9));
            in.push_back(values({gates * 5}, k + 13));
        }
        compare("recurrent", in, [gates](auto& v) {
            using X = std::decay_t<decltype(v[0])>;
            constexpr auto D = std::is_same_v<X, G> ? cl : c::device::kind::cpu;
            std::vector<F::rnn_weights<float, D>> w;
            for (int k = 0; k < 4; ++k) w.push_back({v[1 + 4 * k], v[2 + 4 * k], v[3 + 4 * k], v[4 + 4 * k]});
            const F::rnn_options o{.bidirectional = true};
            if (gates == 4) {
                auto r = F::lstm(v[0], w, o);
                return r.output.sum(1) + r.hidden.sum() + r.cell.sum();
            }
            auto r = gates == 3 ? F::gru(v[0], w, o) : F::rnn(v[0], w, o);
            return r.output.sum(1) + r.hidden.sum();
        });
    }
}

int main() {
    try { (void)G::zeros({1}); }
    catch (const std::exception& e) { std::printf("no OpenCL device, skipped: %s\n", e.what()); return 77; }
    test_activations();
    test_dropout();
    test_embedding();
    test_norms();
    test_overloads();
    test_positional();
    test_attention();
    test_transformer();
    test_conv();
    test_pooling();
    test_unfold();
    test_rnn();
    return test::exit_code();
}
