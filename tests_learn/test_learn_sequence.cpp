// Recurrent layers (rnn, lstm, gru), residual, transformer encoder / decoder, unfold / fold:
// values, gradients, shapes, layers, backends and invalid arguments.
#include <cognitive_learn/functional/functional.hpp>
#include <cognitive_learn/nn/containers/residual.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>
#include <cognitive_learn/nn/layers/dropout.hpp>
#include <cognitive_learn/nn/layers/rnn.hpp>
#include <cognitive_learn/nn/layers/transformer.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_learn/text/token_id.hpp>   // read_flat

#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <vector>

using cognitive::tensor;
using cognitive::shape_t;
namespace F = cognitive::learn::functional;
namespace nn = cognitive::learn::nn;
namespace act = cognitive::learn::activation;
namespace backend = cognitive::backend;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CHECK_THROWS(e) do { bool t = false; try { (void)(e); } catch (const std::exception&) { t = true; } CHECK(t); } while (0)

template<class T>
static bool same(const tensor<T>& a, const tensor<T>& b, double tol = 1e-4) {
    if (a.shape() != b.shape()) return false;
    const auto x = cognitive::learn::text::read_flat(a), y = cognitive::learn::text::read_flat(b);
    for (std::size_t i = 0; i < x.size(); ++i) if (!(std::fabs(x[i] - y[i]) <= tol)) return false;
    return true;
}
template<class T = double>
static tensor<T> make(shape_t shape, double scale = 0.37, bool grad = false) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(0.7 * std::sin(scale * static_cast<double>(i + 1)));
    auto t = tensor<T>::from_flat(shape, v);
    if (grad) t.set_requires_grad(true);
    return t;
}
/// Compares the autograd gradient of sum(f(x) * weights), with respect to `x`, with central differences.
template<class Fn>
static bool grad_ok(Fn f, shape_t shape, double scale = 0.71) {
    auto x = make(shape, scale, true);
    const auto weights = make(f(x).shape(), 1.3);
    (f(x) * weights).sum().backward();
    const auto analytic = cognitive::learn::text::read_flat(*x.grad());
    const auto base = cognitive::learn::text::read_flat(x);
    for (std::size_t i = 0; i < base.size(); ++i) {
        auto up = base, down = base;
        up[i] += 1e-6;
        down[i] -= 1e-6;
        const double d = ((f(tensor<double>::from_flat(shape, up)) * weights).sum().item() -
                          (f(tensor<double>::from_flat(shape, down)) * weights).sum().item()) / 2e-6;
        if (std::fabs(d - analytic[i]) > 1e-6) return false;
    }
    return true;
}

template<class T = double>
static std::vector<F::rnn_weights<T>> cell_weights(std::size_t gates, std::size_t layers, std::size_t dirs,
                                                   std::size_t input, std::size_t hidden, bool grad = false) {
    std::vector<F::rnn_weights<T>> w;
    for (std::size_t l = 0; l < layers; ++l)
    for (std::size_t d = 0; d < dirs; ++d) {
        const double s = 0.29 + 0.11 * static_cast<double>(w.size());
        w.push_back({make<T>({gates * hidden, l == 0 ? input : dirs * hidden}, s, grad),
                     make<T>({gates * hidden, hidden}, s + 0.2, grad), make<T>({gates * hidden}, s + 0.4, grad),
                     make<T>({gates * hidden}, s + 0.6, grad)});
    }
    return w;
}

/// One step of each cell written with tensor operations: an independent reference for the kernels.
static tensor<double> reference(int cell, const tensor<double>& x, const F::rnn_weights<double>& w,
                                std::size_t hidden) {
    const auto rows = [&](const tensor<double>& t, std::size_t g) {
        return tensor<double>(t.slice(0, g * hidden, (g + 1) * hidden).copy());
    };
    tensor<double> h = tensor<double>::zeros({x.shape()[0], hidden}), c = h;
    std::vector<tensor<double>> out;
    for (std::size_t t = 0; t < x.shape()[1]; ++t) {
        const tensor<double> xt = x.select(1, static_cast<std::ptrdiff_t>(t)).copy();
        const auto in = [&](std::size_t g) { return xt.matmul(rows(w.weight_ih, g).transpose(0, 1)) + rows(*w.bias_ih, g); };
        const auto rec = [&](std::size_t g) { return h.matmul(rows(w.weight_hh, g).transpose(0, 1)) + rows(*w.bias_hh, g); };
        if (cell == 0) h = (in(0) + rec(0)).tanh();
        else if (cell == 1) {
            const auto i = act::sigmoid(in(0) + rec(0)), f = act::sigmoid(in(1) + rec(1)), g = (in(2) + rec(2)).tanh(),
                       o = act::sigmoid(in(3) + rec(3));
            c = f * c + i * g;
            h = o * c.tanh();
        } else {
            const auto r = act::sigmoid(in(0) + rec(0)), z = act::sigmoid(in(1) + rec(1));
            const auto n = (in(2) + r * rec(2)).tanh();
            h = n - z * n + z * h;
        }
        out.push_back(h.unsqueeze(1));
    }
    return cognitive::cat(out, 1);
}

static void recurrent_values_and_gradients() {
    const auto x = make({2, 4, 3});
    CHECK(same(F::rnn(x, cell_weights(1, 1, 1, 3, 5)).output, reference(0, x, cell_weights(1, 1, 1, 3, 5)[0], 5), 1e-10));
    CHECK(same(F::lstm(x, cell_weights(4, 1, 1, 3, 5)).output, reference(1, x, cell_weights(4, 1, 1, 3, 5)[0], 5), 1e-10));
    CHECK(same(F::gru(x, cell_weights(3, 1, 1, 3, 5)).output, reference(2, x, cell_weights(3, 1, 1, 3, 5)[0], 5), 1e-10));

    // Gradients of the input, the states and every weight, two layers in both directions.
    const F::rnn_options both{.bidirectional = true};
    for (const std::size_t gates : {std::size_t{1}, std::size_t{4}, std::size_t{3}}) {
        const auto w = cell_weights(gates, 2, 2, 3, 2);
        const auto run = [&](const tensor<double>& in, const tensor<double>& h0, const tensor<double>& c0,
                             const std::vector<F::rnn_weights<double>>& weights) {
            if (gates == 4) {
                auto r = F::lstm<backend::native>(in, h0, c0, weights, both);
                return r.output.sum(1) + r.hidden.sum() + r.cell.sum();
            }
            auto r = gates == 3 ? F::gru<backend::native>(in, h0, weights, both)
                                : F::rnn<backend::native>(in, h0, weights, both);
            return r.output.sum(1) + r.hidden.sum();
        };
        const auto h0 = make({4, 2, 2}, 0.9), c0 = make({4, 2, 2}, 1.7);
        const auto in = make({2, 3, 3}, 0.71);
        CHECK(grad_ok([&](const tensor<double>& t) { return run(t, h0, c0, w); }, {2, 3, 3}));
        CHECK(grad_ok([&](const tensor<double>& t) { return run(in, t, c0, w); }, {4, 2, 2}));
        if (gates == 4) CHECK(grad_ok([&](const tensor<double>& t) { return run(in, h0, t, w); }, {4, 2, 2}));
        for (const std::size_t k : {std::size_t{0}, std::size_t{3}}) {
            const auto with = [&](auto member, const tensor<double>& t) {
                auto copy = w;
                copy[k].*member = t;
                return run(in, h0, c0, copy);
            };
            CHECK(grad_ok([&](const tensor<double>& t) { return with(&F::rnn_weights<double>::weight_ih, t); },
                          w[k].weight_ih.shape()));
            CHECK(grad_ok([&](const tensor<double>& t) { return with(&F::rnn_weights<double>::weight_hh, t); },
                          w[k].weight_hh.shape()));
            const auto bias_with = [&](auto member, const tensor<double>& t) {
                auto copy = w;
                copy[k].*member = t;
                return run(in, h0, c0, copy);
            };
            CHECK(grad_ok([&](const tensor<double>& t) { return bias_with(&F::rnn_weights<double>::bias_ih, t); },
                          {gates * 2}));
            CHECK(grad_ok([&](const tensor<double>& t) { return bias_with(&F::rnn_weights<double>::bias_hh, t); },
                          {gates * 2}));
        }
    }
    CHECK(grad_ok([](const tensor<double>& t) {
        return F::rnn(t, cell_weights(1, 1, 1, 3, 4), {.nonlinearity = F::nonlinearity::relu}).output;
    }, {2, 3, 3}));

    // Layouts: time first and unbatched give the same numbers as batch first.
    const auto w = cell_weights(4, 1, 2, 3, 5);
    const auto y = F::lstm(x, w, {.bidirectional = true});
    CHECK(y.output.shape() == (shape_t{2, 4, 10}) && y.hidden.shape() == (shape_t{2, 2, 5}));
    const auto time_first = F::lstm(tensor<double>(x.transpose(0, 1).copy()), w, {.bidirectional = true, .batch_first = false});
    CHECK(same(tensor<double>(time_first.output.transpose(0, 1).copy()), y.output, 1e-12));
    const auto one = F::lstm(tensor<double>(x.select(0, 1).copy()), w, {.bidirectional = true});
    CHECK(one.output.shape() == (shape_t{4, 10}) && one.hidden.shape() == (shape_t{2, 5}));
    CHECK(same(one.output, tensor<double>(y.output.select(0, 1).copy()), 1e-12));

    CHECK_THROWS(F::lstm(x, {}));
    CHECK_THROWS(F::lstm(x, cell_weights(3, 1, 1, 3, 5)));                              // gru weights
    CHECK_THROWS(F::gru(x, cell_weights(3, 1, 1, 4, 5)));                               // wrong input width
    CHECK_THROWS(F::gru(x, make({1, 3, 5}), cell_weights(3, 1, 1, 3, 5)));              // wrong batch in h0
    CHECK_THROWS(F::gru(x, cell_weights(3, 1, 1, 3, 5), {.bidirectional = true}));      // odd number of sets
    CHECK_THROWS(F::gru(x, cell_weights(3, 1, 1, 3, 5), {.dropout = 2.0}));
    CHECK_THROWS(F::gru<backend::blas>(x, cell_weights(3, 1, 1, 3, 5)));
    CHECK_THROWS(F::gru<backend::onednn>(x, cell_weights(3, 1, 1, 3, 5)));              // double is not float
}

/// oneDNN against the native kernel: outputs and every gradient.
static void recurrent_backends() {
    for (const int cell : {0, 1, 2, 3}) {
        const std::size_t gates = cell == 2 ? 4 : cell == 3 ? 3 : 1;
        const F::rnn_options opt{.bidirectional = true,
                                 .nonlinearity = cell == 1 ? F::nonlinearity::relu : F::nonlinearity::tanh};
        struct run_result { tensor<float> y; std::vector<tensor<float>> grads; };
        const auto run = [&]<class B>(B) {
            auto x = make<float>({4, 20, 16}, 0.013, true);
            auto w = cell_weights<float>(gates, 2, 2, 16, 24, false);
            for (auto& e : w) {
                // relu has no bound: keep the weights small so the sequence does not blow up
                if (cell == 1) { e.weight_ih = e.weight_ih * 0.1f; e.weight_hh = e.weight_hh * 0.1f; }
                for (auto* t : {&e.weight_ih, &e.weight_hh, &*e.bias_ih, &*e.bias_hh}) t->set_requires_grad(true);
            }
            tensor<float> y = x;
            if (gates == 4) { auto r = F::lstm<B>(x, w, opt); y = r.output; (r.output.sum(1).sum() + r.cell.sum() + r.hidden.sum()).backward(); }
            else if (gates == 3) { auto r = F::gru<B>(x, w, opt); y = r.output; (r.output.sum() + r.hidden.sum()).backward(); }
            else { auto r = F::rnn<B>(x, w, opt); y = r.output; (r.output.sum() * 0.1f + r.hidden.sum()).backward(); }
            run_result out{y.detach(), {*x.grad()}};
            for (auto& e : w) {
                for (auto* t : {&e.weight_ih, &e.weight_hh, &*e.bias_ih, &*e.bias_hh}) out.grads.push_back(*t->grad());
            }
            return out;
        };
        const auto native = run(backend::native{});
        const auto automatic = run(backend::automatic{});
        const auto check = [&](const run_result& other) {
            CHECK(same(native.y, other.y, 1e-4));
            for (std::size_t i = 0; i < native.grads.size(); ++i) {
                double scale = 1.0;
                for (float v : cognitive::learn::text::read_flat(native.grads[i])) scale = std::max<double>(scale, std::fabs(v));
                CHECK(same(native.grads[i], other.grads[i], 2e-4 * scale));
            }
        };
        check(automatic);
#if COGNITIVE_HAS_ONEDNN
        const auto onednn = run(backend::onednn{});
        check(onednn);
#endif
    }
#if COGNITIVE_HAS_ONEDNN
    // The backward pass runs on oneDNN as well as the forward pass, for every cell.
    for (const auto cell : {cognitive::rnn_cell::tanh, cognitive::rnn_cell::relu, cognitive::rnn_cell::lstm,
                            cognitive::rnn_cell::gru}) {
        const std::size_t gates = cell == cognitive::rnn_cell::lstm ? 4 : cell == cognitive::rnn_cell::gru ? 3 : 1;
        auto in = make<float>({6, 2, 3}, 0.21, true);
        const auto h = tensor<float>::zeros({2, 4});
        auto r = cognitive::rnn_layer<backend::onednn>(cell, in, h, &h, make<float>({gates * 4, 3}),
                                                       make<float>({gates * 4, 4}));
        CHECK(backend::last_used() == backend::kind::onednn);
        backend::note(backend::kind::none);
        r.output.sum().backward();
        CHECK(backend::last_used() == backend::kind::onednn);
    }
#else
    CHECK_THROWS(F::lstm<backend::onednn>(make<float>({1, 2, 3}), cell_weights<float>(4, 1, 1, 3, 2)));
#endif
}

static void recurrent_layers() {
    nn::lstm<float> l(3, 5, {.num_layers = 2, .bidirectional = true});
    CHECK(l.parameters().size() == 16);
    CHECK(l(make<float>({2, 4, 3})).shape() == (shape_t{2, 4, 10}));
    auto state = l.run(make<float>({2, 4, 3}));
    CHECK(state.hidden.shape() == (shape_t{4, 2, 5}) && state.cell.shape() == (shape_t{4, 2, 5}));
    CHECK(l.run(make<float>({2, 4, 3}), state.hidden, state.cell).output.shape() == (shape_t{2, 4, 10}));
    CHECK(nn::gru<float>(3, 5, {.bias = false}).parameters().size() == 2);
    CHECK(nn::rnn<float>(3, 5)(make<float>({4, 3})).shape() == (shape_t{4, 5}));
    CHECK_THROWS(nn::gru<float>(3, 0));
    CHECK_THROWS(nn::gru<float>(3, 5)(make<float>({2, 4, 2})));

    nn::gru<float> g(3, 5, {.num_layers = 2, .dropout = 0.5});
    const auto x = make<float>({2, 4, 3});
    g.eval();
    CHECK(same(g(x), g(x), 0.0));
    g.train();
    CHECK(!same(g(x), g(x), 1e-6));

    // In sequential, and trained: the loss goes down.
    cognitive::random::seed(3);
    nn::sequential model{nn::lstm<float>(3, 8), nn::linear<float>(8, 1, nn::batch_layout::batch_first)};
    const auto in = make<float>({4, 6, 3}, 0.23);
    const auto target = make<float>({4, 6, 1}, 0.51);
    cognitive::learn::optimizer::adam<float> opt(cognitive::learn::optimizer::adam_config<float>{0.02f});
    for (auto* p : model.parameters()) opt.add_param(*p);
    float first = 0, last = 0;
    for (int step = 0; step < 60; ++step) {
        opt.zero_grad();
        auto d = model(in) - target;
        auto loss = (d * d).sum();
        last = loss.item();
        if (step == 0) first = last;
        loss.backward();
        opt.step();
    }
    CHECK(last < 0.5f * first);
}

static void residual_block() {
    nn::residual block{nn::linear<float>(3, 3), nn::relu<float>{}};
    const auto x = make<float>({3, 2});
    CHECK(same(block(x), x + nn::relu<float>{}(block.layer<0>()(x))));
    CHECK(block.parameters().size() == 2);

    nn::residual down{nn::shortcut{nn::linear<float>(3, 4)}, nn::linear<float>(3, 4)};
    CHECK(down(x).shape() == (shape_t{4, 2}));
    CHECK(down.parameters().size() == 4);

    nn::sequential model{block, nn::residual{nn::dropout<float>(0.5)}};
    model.eval();
    CHECK(same(model(x), block(x) * 2.0f, 1e-6));      // x + dropout(x) is 2x in evaluation mode

    nn::residual wrong{nn::linear<float>(3, 1)};          // would broadcast silently
    CHECK_THROWS(wrong(x));
    auto in = make<float>({3, 2}, 0.4, true);
    nn::residual<float, nn::identity_shortcut, nn::relu<float>> id{nn::relu<float>{}};
    id(in).sum().backward();
    CHECK(in.grad().has_value());
}

static void transformers() {
    cognitive::random::seed(11);
    const auto x = make<float>({2, 5, 8}, 0.19);
    const auto memory = make<float>({2, 7, 8}, 0.33);

    nn::transformer_encoder_layer<float> layer(8, 16, {.num_heads = 2});
    CHECK(layer(x).shape() == x.shape());
    CHECK(layer.parameters().size() == 16);
    CHECK(same(layer(x), F::transformer_encoder_layer(x, layer.weights(), {.num_heads = 2})));
    CHECK(layer(make<float>({5, 8})).shape() == (shape_t{5, 8}));

    nn::transformer_encoder<float> encoder(2, 8, 16, {.num_heads = 2, .norm_first = true,
                                                      .activation = F::feed_forward_activation::gelu});
    CHECK(encoder(x).shape() == x.shape());
    CHECK(encoder.parameters().size() == 2 * 16 + 2);

    nn::transformer_decoder<float> decoder(2, 8, 16, {{.num_heads = 2}});
    const auto y = decoder(x, memory);
    CHECK(y.shape() == x.shape());
    CHECK(decoder.parameters().size() == 2 * 26);
    y.sum().backward();
    for (auto* p : decoder.parameters()) CHECK(p->grad().has_value());

    // The target mask is causal: changing the last step leaves the earlier outputs alone.
    auto changed = tensor<float>(x.copy());
    changed(0, 4, 0) = 3.0f;
    const auto y2 = decoder(changed, memory);
    CHECK(same(tensor<float>(y.slice(1, 0, 4).copy()), tensor<float>(y2.slice(1, 0, 4).copy()), 1e-6));
    CHECK(!same(y, y2, 1e-6));

    nn::transformer_encoder<float> noisy(1, 8, 16, {.num_heads = 2, .dropout = 0.5});
    CHECK(!same(noisy(x), noisy(x), 1e-6));
    noisy.eval();
    CHECK(same(noisy(x), noisy(x), 0.0));

    CHECK_THROWS((nn::transformer_encoder_layer<float>(8, 16, {.num_heads = 3})));
    CHECK_THROWS((nn::transformer_encoder<float>(0, 8, 16)));
    CHECK_THROWS(layer(make<float>({2, 2, 5, 8})));
    CHECK_THROWS(decoder(x, make<float>({7, 8})));
}

static void unfold_and_fold() {
    const auto x = tensor<float>::from_flat(shape_t{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    CHECK(same(F::unfold(x, 2), tensor<float>::from_flat(shape_t{1, 4, 4}, std::vector<float>{
        1, 2, 4, 5,  2, 3, 5, 6,  4, 5, 7, 8,  5, 6, 8, 9})));
    // fold(unfold(x)) counts how many blocks cover each element
    CHECK(same(F::fold(F::unfold(x, 2), {3, 3}, 2), x * tensor<float>::from_flat(shape_t{1, 1, 3, 3},
        std::vector<float>{1, 2, 1, 2, 4, 2, 1, 2, 1})));
    CHECK(F::unfold(make<float>({3, 5, 6}), 3, 2, 1).shape() == (shape_t{27, 9}));
    CHECK(F::unfold_nd<1>(make<float>({2, 3, 7}), {.kernel = {3}}).shape() == (shape_t{2, 9, 5}));
    CHECK(F::fold_nd<3>(make<float>({2, 16, 1}), {2, 2, 2}, {.kernel = {2, 2, 2}}).shape() == (shape_t{2, 2, 2, 2, 2}));

    const F::unfold_options<2> o{.kernel = {2, 3}, .stride = {2, 1}, .padding = {1, 0}, .dilation = {1, 2}};
    CHECK(grad_ok([&](const tensor<double>& t) { return F::unfold(t, o); }, {2, 2, 5, 6}));
    const auto columns = F::unfold(make({2, 2, 5, 6}), o).shape();
    CHECK(grad_ok([&](const tensor<double>& t) { return F::fold(t, {5, 6}, o); }, columns));

    CHECK_THROWS(F::unfold(x, 4));
    CHECK_THROWS(F::unfold(x, 2, 0));
    CHECK_THROWS(F::unfold(make<float>({3, 3}), 2));
    CHECK_THROWS(F::fold(make<float>({1, 5, 4}), {3, 3}, 2));        // 5 rows, 4 kernel cells
    CHECK_THROWS(F::fold(make<float>({1, 4, 3}), {3, 3}, 2));        // 4 blocks expected
}

int main() {
    recurrent_values_and_gradients();
    recurrent_backends();
    recurrent_layers();
    residual_block();
    transformers();
    unfold_and_fold();
    if (failures == 0) std::printf("all checks passed\n");
    return failures == 0 ? 0 : 1;
}
