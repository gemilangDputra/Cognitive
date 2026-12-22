// nn layers built on nn::module: flatten, embedding, dropout, layer_norm, batch_norm, the conv backend selector,
// and the training / evaluation mode (module, sequential, trainer).
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/batch_norm.hpp>
#include <cognitive_learn/nn/layers/conv_nd.hpp>
#include <cognitive_learn/nn/layers/dropout.hpp>
#include <cognitive_learn/nn/layers/embedding.hpp>
#include <cognitive_learn/nn/layers/flatten.hpp>
#include <cognitive_learn/nn/layers/layer_norm.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/functional/functional.hpp>

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace nn = cognitive::learn::nn;
namespace F = cognitive::learn::functional;
namespace backend = cognitive::backend;
using nn::batch_layout;

static tensor<double> pattern(shape_t shape, double scale = 0.37) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<double>(i) * scale) + 0.1 * static_cast<double>(i % 5);
    return tensor<double>::from_flat(std::move(shape), v);
}

static void layer_concepts() {
    static_assert(nn::layer_like<nn::flatten<float>, float>);
    static_assert(nn::layer_like<nn::embedding<float>, float>);
    static_assert(nn::layer_like<nn::dropout<float>, float>);
    static_assert(nn::layer_like<nn::layer_norm<float>, float>);
    static_assert(nn::layer_like<nn::batch_norm<float>, float>);
    static_assert(std::is_same_v<nn::flatten<double>::value_type, double>);
}

static void flatten_layer() {
    const auto x = pattern({2, 3, 4, 5});
    nn::flatten<double> f;                       // the default: keep the batch dimension
    CHECK(f(x).shape() == (shape_t{2, 60}));
    CHECK(f(pattern({2, 7})).shape() == (shape_t{2, 7}));   // nothing to merge
    CHECK(f(pattern({7})).shape() == (shape_t{7}));
    CHECK(f.parameters().empty());
    nn::flatten<double> all(0);
    CHECK(all(x).shape() == (shape_t{120}));
    nn::flatten<double> tail(2, 3);
    CHECK(tail(x).shape() == (shape_t{2, 3, 20}));
    CHECK(tail.start_dim() == 2 && tail.end_dim() == 3);
    // the same as the functional form, and `flatten<T>{}` still builds
    CHECK(test::close(test::flat(f(x)), test::flat(F::flatten(x, 1))));
    nn::flatten<double> braces{};
    CHECK(braces(x).shape() == (shape_t{2, 60}));
}

static void embedding_layer() {
    cognitive::random::seed(3);
    nn::embedding<double> emb(6, 4);
    CHECK(emb.num_embeddings() == 6 && emb.embedding_dim() == 4 && !emb.padding_idx());
    auto params = emb.parameters();
    CHECK(params.size() == 1 && params[0]->shape() == (shape_t{6, 4}) && params[0]->requires_grad());

    const auto ids = tensor<double>::from_flat({2, 3}, std::vector<double>{0, 5, 2, 2, 1, 0});
    const auto y = emb(ids);
    CHECK(y.shape() == (shape_t{2, 3, 4}));
    CHECK(test::close(test::flat(y), test::flat(F::embedding(ids, emb.weight()))));
    // the row of id 5 is the 6th row of the weight
    const auto w = test::flat(emb.weight());
    const auto yv = test::flat(y);
    for (int k = 0; k < 4; ++k) CHECK(yv[1 * 4 + k] == w[5 * 4 + k]);

    // ids of another type go through lookup()
    const auto iids = tensor<std::int64_t>::from_flat({2}, std::vector<std::int64_t>{3, 3});
    CHECK(emb.lookup(iids).shape() == (shape_t{2, 4}));

    y.sum().backward();
    CHECK(params[0]->grad().has_value());
    const auto g = test::flat(*params[0]->grad());
    CHECK(g[0 * 4] == 2.0 && g[2 * 4] == 2.0 && g[1 * 4] == 1.0 && g[3 * 4] == 0.0 && g[4 * 4] == 0.0);

    // a padding row starts at zero and is never trained
    nn::embedding<double> pad(5, 3, 2);
    CHECK(pad.padding_idx() && *pad.padding_idx() == 2);
    const auto pw = test::flat(pad.weight());
    CHECK(pw[6] == 0.0 && pw[7] == 0.0 && pw[8] == 0.0);
    pad(tensor<double>::from_flat({3}, std::vector<double>{2, 1, 2})).sum().backward();
    const auto pg = test::flat(*pad.parameters()[0]->grad());
    CHECK(pg[6] == 0.0 && pg[3] == 1.0);

    CHECK_THROWS(emb(tensor<double>::from_flat({1}, std::vector<double>{6})), std::out_of_range);
    CHECK_THROWS(emb(tensor<double>::from_flat({1}, std::vector<double>{0.5})), std::invalid_argument);
    CHECK_THROWS(nn::embedding<double>(5, 3, 5), std::out_of_range);
}

static void dropout_layer() {
    nn::dropout<double> d(0.5);
    CHECK(d.parameters().empty() && d.p() == 0.5 && d.training());
    const auto x = tensor<double>::ones({200, 50});
    cognitive::random::seed(11);
    std::size_t zeros = 0;
    for (double v : test::flat(d(x))) zeros += v == 0.0;
    CHECK(zeros > 4000 && zeros < 6000);
    d.eval();
    CHECK(!d.training());
    CHECK(test::close(test::flat(d(x)), test::flat(x)));
    d.train();
    CHECK(d.training());
    d.train(false);
    CHECK(!d.training());
    CHECK_THROWS(nn::dropout<double>(1.5), std::invalid_argument);
    CHECK_THROWS(nn::dropout<double>(-0.5), std::invalid_argument);
    nn::dropout<double> def;
    CHECK(def.p() == 0.5);
}

static void layer_norm_layer() {
    // batch_first: x {N, 6}
    nn::layer_norm<double> ln(6, 1e-5, true, batch_layout::batch_first);
    auto params = ln.parameters();
    CHECK(params.size() == 2 && params[0]->shape() == (shape_t{6}) && params[1]->shape() == (shape_t{6}));
    CHECK(test::close(test::flat(*params[0]), std::vector<double>(6, 1.0)));
    CHECK(test::close(test::flat(*params[1]), std::vector<double>(6, 0.0)));
    const auto x = pattern({4, 6});
    CHECK(test::close(test::flat(ln(x)), test::flat(F::layer_norm(x, {6}))));

    // two trailing dimensions
    nn::layer_norm<double> l2({3, 4}, 1e-5, true, batch_layout::batch_first);
    CHECK(l2.parameters()[0]->shape() == (shape_t{3, 4}));
    CHECK(l2(pattern({2, 3, 4})).shape() == (shape_t{2, 3, 4}));
    CHECK(l2.normalized_shape() == (shape_t{3, 4}));

    // columns: x {features, N}; normalizes dimension 0
    nn::layer_norm<double> lc(6);
    CHECK(lc.layout() == batch_layout::columns && lc.parameters()[0]->shape() == (shape_t{6, 1}));
    const auto xc = pattern({6, 4});
    CHECK(test::close(test::flat(lc(xc)), test::flat(F::layer_norm(xc.transpose(0, 1), {6}).transpose(0, 1))));

    // no affine: no parameters
    nn::layer_norm<double> plain(6, 1e-5, false, batch_layout::batch_first);
    CHECK(plain.parameters().empty() && !plain.affine());
    CHECK(test::close(test::flat(plain(x)), test::flat(F::layer_norm(x, {6}))));

    // training: the scale and shift get a gradient
    const auto y = ln(x);
    (y * pattern(y.shape(), 0.9)).sum().backward();
    CHECK(params[0]->grad().has_value() && params[1]->grad().has_value());

    CHECK_THROWS(ln(pattern({4, 5})), std::invalid_argument);
    CHECK_THROWS(lc(pattern({5, 4})), std::invalid_argument);
    CHECK_THROWS(nn::layer_norm<double>(shape_t{2, 3}), std::invalid_argument);     // columns takes one dimension
    CHECK_THROWS(nn::layer_norm<double>(shape_t{}, 1e-5, true, batch_layout::batch_first), std::invalid_argument);
    CHECK_THROWS(nn::layer_norm<double>(4, -1.0), std::invalid_argument);
}

static void batch_norm_layer() {
    nn::batch_norm<double> bn(3, 1e-5, 0.1, true, batch_layout::batch_first);
    auto params = bn.parameters();
    CHECK(params.size() == 2 && params[0]->shape() == (shape_t{3}));
    CHECK(bn.num_features() == 3 && bn.training());

    const auto x = pattern({6, 3, 4});
    const auto y = bn(x);                      // training: batch statistics
    CHECK(y.shape() == x.shape());
    CHECK(std::fabs(test::flat(bn.running_mean())[0]) > 0);   // moved away from 0
    const auto after_train = test::flat(bn.running_mean());

    bn.eval();
    const auto z = bn(x);                      // evaluation: the running statistics, which stay as they are
    CHECK(test::flat(bn.running_mean()) == after_train);
    auto rm = bn.running_mean().detach();
    auto rv = bn.running_var().detach();
    CHECK(test::close(test::flat(z), test::flat(F::batch_norm(x, rm, rv, tensor<double>::ones({3}), tensor<double>::zeros({3}), false))));

    // evaluation and training differ
    CHECK(!test::close(test::flat(z), test::flat(y), 1e-3));

    // columns: x {C, N}
    nn::batch_norm<double> bc(3);
    CHECK(bc.layout() == batch_layout::columns);
    const auto xc = pattern({3, 8});
    const auto yc = test::flat(bc(xc));
    for (int c = 0; c < 3; ++c) {
        double mean = 0;
        for (int n = 0; n < 8; ++n) mean += yc[c * 8 + n] / 8;
        CHECK(std::fabs(mean) < 1e-9);
    }

    // no affine
    nn::batch_norm<double> plain(3, 1e-5, 0.1, false, batch_layout::batch_first);
    CHECK(plain.parameters().empty());
    CHECK(plain(pattern({5, 3})).shape() == (shape_t{5, 3}));

    // gradients reach the scale and shift
    nn::batch_norm<double> g(3, 1e-5, 0.1, true, batch_layout::batch_first);
    (g(pattern({5, 3})) * pattern({5, 3}, 0.8)).sum().backward();
    CHECK(g.parameters()[0]->grad().has_value() && g.parameters()[1]->grad().has_value());

    CHECK_THROWS(bn(pattern({6, 4, 4})), std::invalid_argument);        // wrong channel count
    CHECK_THROWS(bc(pattern({4, 8})), std::invalid_argument);
    CHECK_THROWS(nn::batch_norm<double>(3, -1.0), std::invalid_argument);
    CHECK_THROWS(nn::batch_norm<double>(3, 1e-5, 2.0), std::invalid_argument);
}

static void conv_backend_selector() {
    // the default is automatic, and the alias keeps its old meaning
    static_assert(std::is_same_v<nn::conv2d<double>, nn::conv_layer<2, double, backend::automatic>>);
    static_assert(std::is_same_v<nn::conv2d<double>::backend_type, backend::automatic>);
    static_assert(std::is_same_v<nn::conv1d<float, backend::native>, nn::conv_layer<1, float, backend::native>>);
    static_assert(std::is_same_v<nn::conv3d<float, backend::blas>::backend_type, backend::blas>);

    nn::conv2d<double, backend::native> c(2, 4, 3, 1, 1);
    const auto x = pattern({2, 2, 6, 6});
    const auto y = c(x);
    CHECK(backend::last_used() == backend::kind::native);
    CHECK(y.shape() == (shape_t{2, 4, 6, 6}));
    auto params = c.parameters();
    cognitive::conv2d_options o;
    o.padding = {1, 1};
    CHECK(test::close(test::flat(y), test::flat(cognitive::conv2d<backend::native>(x, *params[0], *params[1], o))));
    y.sum().backward();
    CHECK(params[0]->grad().has_value() && backend::last_used() == backend::kind::native);

    nn::conv1d<double, backend::native> c1(2, 3, 3);
    CHECK(c1(pattern({4, 2, 9})).shape() == (shape_t{4, 3, 7}));
    nn::conv3d<double, backend::native> c3(1, 2, 2);
    CHECK(c3(pattern({1, 1, 4, 4, 4})).shape() == (shape_t{1, 2, 3, 3, 3}));

    // BLAS and oneDNN are strict: a build without them reports an error, one with them runs them
    if constexpr (backend::compiled_in<backend::blas>) {
        nn::conv2d<double, backend::blas> b(2, 4, 3, 1, 1);
        const auto by = b(x);
        CHECK(backend::last_used() == backend::kind::blas);
        CHECK(by.shape() == (shape_t{2, 4, 6, 6}));
        // the same weights on native and blas give the same output
        nn::conv2d<double, backend::native> n(2, 4, 3, 1, 1);
        *n.parameters()[0] = b.parameters()[0]->detach();
        *n.parameters()[1] = b.parameters()[1]->detach();
        CHECK(test::close(test::flat(n(x)), test::flat(by), 1e-9));
    } else {
        nn::conv2d<double, backend::blas> b(2, 4, 3, 1, 1);
        CHECK_THROWS(b(x), std::exception);
    }
    if constexpr (!backend::compiled_in<backend::onednn>) {
        nn::conv2d<float, backend::onednn> o2(1, 2, 3);
        CHECK_THROWS(o2(tensor<float>::ones({1, 1, 5, 5})), std::exception);
    }
    // eigen has no convolution
    nn::conv2d<double, backend::eigen> e(1, 2, 3);
    CHECK_THROWS(e(pattern({1, 1, 5, 5})), std::exception);
}

static void modes_in_sequential() {
    nn::sequential model{nn::linear<double>(4, 6, batch_layout::batch_first), nn::batch_norm<double>(6, 1e-5, 0.1, true, batch_layout::batch_first),
                         nn::relu<double>{}, nn::dropout<double>(0.5), nn::linear<double>(6, 2, batch_layout::batch_first)};
    CHECK(model.training());
    CHECK(model.layer<3>().training());
    model.eval();
    CHECK(!model.training() && !model.layer<1>().training() && !model.layer<3>().training());
    model.train();
    CHECK(model.training() && model.layer<1>().training() && model.layer<3>().training());
    CHECK(model.num_parameters() == 4 * 6 + 6 + 6 + 6 + 6 * 2 + 2);   // linear, batch_norm weight + bias, linear

    // in evaluation mode the output is deterministic, in training mode dropout makes it vary
    const auto x = pattern({8, 4});
    model.eval();
    const auto a = test::flat(model(x));
    const auto b = test::flat(model(x));
    CHECK(a == b);

    // a scope sets a mode and puts the previous one back
    {
        nn::training_scope<decltype(model)> scope(model, true);
        CHECK(model.training() && model.layer<3>().training());
    }
    CHECK(!model.training() && !model.layer<3>().training());

    // a nested sequential gets the change too
    nn::sequential inner{nn::dropout<double>(0.1)};
    nn::sequential outer{nn::relu<double>{}, std::move(inner)};
    outer.eval();
    CHECK(!outer.layer<1>().training() && !outer.layer<1>().layer<0>().training());
}

static void trainer_switches_modes() {
    // Two clusters, a model with batch_norm and dropout: fit trains in training mode, evaluate and predict
    // run in evaluation mode and leave the model in the mode it had.
    cognitive::random::seed(21);
    std::mt19937 rng{4};
    std::normal_distribution<float> noise(0.0f, 0.3f);
    std::vector<nn::sample<float>> data;
    for (int i = 0; i < 80; ++i) {
        const int cls = i % 2;
        std::vector<float> xs{(cls ? 2.0f : -2.0f) + noise(rng), noise(rng)};
        std::vector<float> t(2, 0.0f);
        t[cls] = 1.0f;
        data.push_back({tensor<float>::from_flat({2, 1}, xs), tensor<float>::from_flat({2, 1}, t)});
    }
    nn::sequential model{nn::linear<float>(2, 8), nn::batch_norm<float>(8), nn::relu<float>{}, nn::dropout<float>(0.2),
                         nn::linear<float>(8, 2), nn::softmax<float>(0)};
    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return cognitive::learn::loss::categorical_cross_entropy(p, t, cognitive::learn::loss::reduction::mean, 0);
    };
    cognitive::learn::optimizer::sgd<float> opt(cognitive::learn::optimizer::sgd_config<float>{0.1f, 0.9f});
    nn::trainer trainer(model, loss, opt);
    const auto losses = trainer.fit(data, 25, 16, rng);
    CHECK(losses.back() < losses.front());
    CHECK(model.training());                       // fit leaves it in training mode

    model.eval();
    const auto m = trainer.evaluate(data, 16);
    CHECK(!model.training());                      // evaluate restores what it found
    CHECK(m.accuracy > 0.9);
    model.train();
    const auto m2 = trainer.evaluate(data, 16);
    CHECK(model.training());                       // ... which was training here
    CHECK(std::fabs(m.loss - m2.loss) < 1e-9);     // but it ran in evaluation mode both times
    // predict works for one sample with batch_norm, which would fail in training mode
    CHECK(trainer.predict(tensor<float>::from_flat({2, 1}, std::vector<float>{2.0f, 0.0f})) == 1);
    CHECK(trainer.predict(tensor<float>::from_flat({2, 1}, std::vector<float>{-2.0f, 0.0f})) == 0);
    CHECK(model.training());
}

static void conv_model_with_norm_layers() {
    // conv -> batch_norm -> relu -> flatten -> dropout -> linear, batch_first, one training step runs end to end
    cognitive::random::seed(8);
    nn::sequential model{nn::conv2d<float>(1, 4, 3), nn::batch_norm<float>(4, 1e-5, 0.1, true, batch_layout::batch_first), nn::relu<float>{},
                         nn::flatten<float>{}, nn::dropout<float>(0.25), nn::linear<float>(4 * 4 * 4, 2, batch_layout::batch_first),
                         nn::softmax<float>(-1)};
    const auto x = tensor<float>::randn({6, 1, 6, 6});
    const auto y = model(x);
    CHECK(y.shape() == (shape_t{6, 2}));
    y.sum().backward();
    for (auto* p : model.parameters()) CHECK(p->grad().has_value());
}

int main() {
    layer_concepts();
    flatten_layer();
    embedding_layer();
    dropout_layer();
    layer_norm_layer();
    batch_norm_layer();
    conv_backend_selector();
    modes_in_sequential();
    trainer_switches_modes();
    conv_model_with_norm_layers();
    return test::exit_code();
}
