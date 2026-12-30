// Pooling, attention, positional encodings: values, gradients, layers, and native vs oneDNN.
#include <cognitive_learn/functional/functional.hpp>
#include <cognitive_learn/nn/layers/attention.hpp>
#include <cognitive_learn/text/token_id.hpp>   // read_flat
#include <cognitive_learn/nn/layers/avg_pool.hpp>
#include <cognitive_learn/nn/layers/global_avg_pool.hpp>
#include <cognitive_learn/nn/layers/max_pool.hpp>
#include <cognitive_learn/nn/layers/positional_encoding.hpp>

#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

using cognitive::tensor;
using cognitive::shape_t;
namespace F = cognitive::learn::functional;
namespace nn = cognitive::learn::nn;
namespace backend = cognitive::backend;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CHECK_THROWS(e) do { bool t = false; try { (void)(e); } catch (const std::exception&) { t = true; } CHECK(t); } while (0)

static bool same(const tensor<float>& a, const tensor<float>& b, float tol = 1e-4f) {
    if (a.shape() != b.shape()) return false;
    const auto x = cognitive::learn::text::read_flat(a), y = cognitive::learn::text::read_flat(b);
    for (std::size_t i = 0; i < x.size(); ++i) if (!(std::fabs(x[i] - y[i]) <= tol)) return false;
    return true;
}
static tensor<float> make(shape_t shape, float scale = 0.37f, bool grad = false) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(scale * static_cast<float>(i + 1));
    auto t = tensor<float>::from_flat(shape, v);
    if (grad) t.set_requires_grad(true);
    return t;
}
/// Compares the autograd gradient of sum(f(x) * weights) with central differences.
template<class Fn>
static bool grad_ok(Fn f, shape_t shape) {
    auto x = make(shape, 0.71f, true);
    const auto weights = make(f(x).shape(), 1.3f);
    (f(x) * weights).sum().backward();
    const auto analytic = cognitive::learn::text::read_flat(*x.grad());
    const auto base = cognitive::learn::text::read_flat(x);
    for (std::size_t i = 0; i < base.size(); ++i) {
        auto up = base, down = base;
        up[i] += 1e-3f;
        down[i] -= 1e-3f;
        const float d = ((f(tensor<float>::from_flat(shape, up)) * weights).sum().item() -
                         (f(tensor<float>::from_flat(shape, down)) * weights).sum().item()) / 2e-3f;
        if (std::fabs(d - analytic[i]) > 5e-3f) return false;
    }
    return true;
}

// `native` is strict through attention: the scaling, the masks and the softmax gradient stay on the native
// kernels even for inputs large enough for `automatic` to pick oneDNN / Eigen.
static void attention_native_is_strict() {
    std::vector<float> v(128 * 192);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = std::sin(static_cast<float>(i) * 0.013f);
    const tensor<float> q = tensor<float>::from_flat({1, 128, 192}, v), k = q.copy(), x = q.copy();
    const tensor<float> mask = tensor<float>::zeros({128, 128});
    tensor<float> a = x.copy();
    a.set_requires_grad(true);
    backend::note(backend::kind::none);
    tensor<float> y = F::scaled_dot_product_attention<backend::native>(q, k, a, mask, {.causal = true});
    CHECK(backend::last_used() == backend::kind::native);
    backend::note(backend::kind::none);
    y.sum().backward();
    CHECK(backend::last_used() == backend::kind::native);
}

int main() {
    attention_native_is_strict();
    auto x = tensor<float>::from_flat(shape_t{1, 1, 4}, std::vector<float>{1, 3, 2, 4});
    CHECK(same(F::max_pool1d(x, 2), tensor<float>::from_flat(shape_t{1, 1, 2}, std::vector<float>{3, 4})));
    CHECK(same(F::avg_pool1d(x, 2), tensor<float>::from_flat(shape_t{1, 1, 2}, std::vector<float>{2, 3})));
    CHECK(same(F::global_avg_pool(x), tensor<float>::from_flat(shape_t{1, 1}, std::vector<float>{2.5f})));
    CHECK(F::max_pool2d(make({2, 3, 5, 5}), 3, 2, 1).shape() == (shape_t{2, 3, 3, 3}));
    CHECK(F::avg_pool3d(make({2, 4, 4, 4}), 2).shape() == (shape_t{2, 2, 2, 2}));
    CHECK_THROWS(F::max_pool1d(x, 2, 2, 2));
    {
        const auto s = tensor<float>::from_flat(shape_t{1, 1, 5}, std::vector<float>{1, 5, 2, 3, 4});
        const auto of = [](std::vector<float> v) { return tensor<float>::from_flat(shape_t{1, 1, v.size()}, v); };
        CHECK(same(F::max_pool1d(s, 2), of({5, 3})));
        CHECK(same(F::max_pool1d(s, 2, 2, 0, 1, true), of({5, 3, 4})));
        CHECK(same(F::max_pool1d(s, 2, 1, 0, 2), of({2, 5, 4})));
        CHECK(same(F::avg_pool1d(s, 2, 2, 0, true), of({3, 2.5f, 4})));                  // ceil cell not counted
        CHECK(same(F::avg_pool1d(s, 3, 3, 1, true), of({2, 3})));                 // hand value: (0+1+5)/3, (2+3+4)/3
        CHECK_THROWS(F::max_pool1d(of({1, 2}), 2, 1, 1, 3));                            // window only on padding
        CHECK_THROWS(F::avg_pool1d(s, cognitive::pool_options<1>{{2}, {0}, {0}, true, {2}, false}));
    }
    CHECK(grad_ok([](const tensor<float>& t) { return F::max_pool2d<backend::native>(t, 2, 2, 1, 2, true); }, {1, 2, 6, 5}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::avg_pool2d<backend::native>(t, 3, 2, 1, true); }, {1, 2, 6, 5}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::max_pool2d<backend::native>(t, 3, 2, 1); }, {1, 2, 5, 4}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::avg_pool2d<backend::native>(t, 3, 2, 1); }, {1, 2, 5, 4}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::global_avg_pool(t); }, {2, 3, 4}));

#if COGNITIVE_HAS_ONEDNN
    for (bool is_max : {true, false}) {
        for (bool include : {true, false}) {
            cognitive::pool_options<2> o{{3, 3}, {2, 2}, {1, 1}, include};
            auto a = make({3, 4, 9, 7}, 0.11f, true), b = make({3, 4, 9, 7}, 0.11f, true);
            auto ya = is_max ? F::max_pool2d<backend::native>(a, o) : F::avg_pool2d<backend::native>(a, o);
            auto yb = is_max ? F::max_pool2d<backend::onednn>(b, o) : F::avg_pool2d<backend::onednn>(b, o);
            CHECK(backend::last_used() == backend::kind::onednn);
            CHECK(same(ya, yb));
            const auto w = make(ya.shape(), 0.9f);
            (ya * w).sum().backward();
            (yb * w).sum().backward();
            CHECK(same(*a.grad(), *b.grad()));
        }
    }
    // native and automatic (oneDNN where it can) agree over many sizes, with ceil_mode and dilation
    int compared = 0, by_onednn = 0;
    for (std::size_t len = 33; len <= 38; ++len)
    for (std::size_t k = 1; k <= 3; ++k)
    for (std::size_t s = 1; s <= 3; ++s)
    for (std::size_t pad = 0; pad <= k / 2; ++pad)
    for (std::size_t dil = 1; dil <= 2; ++dil)
    for (int flags = 0; flags < 8; ++flags) {
        const bool is_max = flags & 1, ceil = flags & 2, include = flags & 4;
        if (!is_max && dil != 1) continue;
        cognitive::pool_options<2> o{{k, k}, {s, s}, {pad, pad}, include, {dil, dil}, ceil};
        try {
            auto a = make({2, 16, len, len}, 0.13f, true), b = make({2, 16, len, len}, 0.13f, true);
            auto ya = is_max ? F::max_pool2d<backend::native>(a, o) : F::avg_pool2d<backend::native>(a, o);
            auto yb = is_max ? F::max_pool2d(b, o) : F::avg_pool2d(b, o);
            by_onednn += backend::last_used() == backend::kind::onednn;
            const auto w = make(ya.shape(), 0.9f);
            (ya * w).sum().backward();
            (yb * w).sum().backward();
            ++compared;
            if (!same(ya, yb) || !same(*a.grad(), *b.grad())) {
                std::printf("mismatch len %zu k %zu s %zu pad %zu dil %zu flags %d\n", len, k, s, pad, dil, flags);
                ++failures;
            }
        } catch (const std::exception& e) {
            std::printf("unexpected: %s\n", e.what());
            ++failures;
        }
    }
    std::printf("sweep: %d compared, %d ran on oneDNN\n", compared, by_onednn);
    CHECK(by_onednn > compared / 2);
    {
        auto q = make({2, 5, 8}, 0.2f, true), q2 = make({2, 5, 8}, 0.2f, true);
        const auto k = make({2, 6, 8}, 0.3f), v = make({2, 6, 4}, 0.5f);
        auto a = F::scaled_dot_product_attention<backend::native>(q, k, v, {.causal = true});
        auto b = F::scaled_dot_product_attention<backend::onednn>(q2, k, v, {.causal = true});
        CHECK(same(a, b));
        a.sum().backward();
        b.sum().backward();
        CHECK(same(*q.grad(), *q2.grad()));
    }
#else
    std::printf("oneDNN not compiled in: comparison skipped\n");
#endif

    // Causal: the first step only sees itself, so it returns v[0].
    const auto q = make({1, 3, 4}, 0.2f), v = make({1, 3, 4}, 0.9f);
    const auto y = F::scaled_dot_product_attention(q, q, v, {.causal = true});
    for (std::size_t i = 0; i < 4; ++i) CHECK(std::fabs(y.at({0, 0, i}) - v.at({0, 0, i})) < 1e-5f);
    CHECK(F::cross_attention(make({2, 3, 4}), make({2, 5, 4})).shape() == (shape_t{2, 3, 4}));
    CHECK(F::self_attention(make({3, 4})).shape() == (shape_t{3, 4}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::self_attention(t, {.causal = true}); }, {2, 3, 4}));
    CHECK(grad_ok([](const tensor<float>& t) { return F::rotary_embedding(t, 2); }, {2, 3, 4}));
    CHECK(same(F::rotary_embedding(make({1, 4})), make({1, 4})));          // position 0 is unchanged
    CHECK(std::fabs(F::positional_table<float>(2, 4).at({0, 1}) - 1.0f) < 1e-6f);
    CHECK_THROWS(F::rotary_embedding(make({2, 3})));

    nn::multi_head_attention<float> mha(8, 2, {.attention = {.causal = true}, .rotary = true});
    auto in = make({2, 5, 8}, 0.4f);
    auto out = mha(in);
    CHECK(out.shape() == (shape_t{2, 5, 8}));
    out.sum().backward();
    for (auto* p : mha.parameters()) CHECK(p->grad());
    CHECK(mha(make({5, 8})).shape() == (shape_t{5, 8}));
    // the functional form and a causal prefix agree
    CHECK(same(mha(make({1, 3, 8}, 0.4f)), mha(make({3, 8}, 0.4f)).unsqueeze(0)));
    F::attention_weights<float> w{make({4, 4}, 0.21f), make({4, 4}, 0.33f), make({4, 4}, 0.45f), make({4, 4}, 0.57f)};
    CHECK(grad_ok([&](const tensor<float>& t) { return F::multi_head_attention(t, t, t, 2, w); }, {2, 3, 4}));
    nn::self_attention<float> sa(8);
    CHECK(sa(in).shape() == (shape_t{2, 5, 8}));
    nn::cross_attention<float> ca(8, 4, {}, 6);
    CHECK(ca(in, make({2, 7, 6})).shape() == (shape_t{2, 5, 8}));
    CHECK_THROWS(nn::multi_head_attention<float>(8, 3));
    CHECK(nn::scaled_dot_product_attention<float>{}(in).shape() == in.shape());
    CHECK(nn::max_pool1d<float>(2)(x).shape() == (shape_t{1, 1, 2}));
    CHECK(nn::avg_pool1d<float>(2)(x).shape() == (shape_t{1, 1, 2}));
    CHECK(nn::global_avg_pool<float>{}(x).shape() == (shape_t{1, 1}));
    CHECK(nn::positional_encoding<float>{}(in).shape() == in.shape());
    CHECK(nn::rotary_embedding<float>{}(in).shape() == in.shape());

    if (failures == 0) std::printf("attention/pool checks passed\n");
    else std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
