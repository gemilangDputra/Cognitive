// conv1d / conv2d / conv3d: values against a direct reference, every backend against native, gradients
// against finite differences, layouts, errors.
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cognitive_learn/functional/convolution.hpp>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace be = cognitive::backend;
namespace cfg = cognitive::config;

template<typename T>
static tensor<T> pattern(shape_t shape, double shift) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(std::sin(static_cast<double>(i) * 0.7 + shift));
    return tensor<T>::from_flat(std::move(shape), v);
}

/// The definition, written with explicit padding checks. `x` is {N, C, spatial...} padded to 3 slots by the caller.
struct ref_case {
    std::size_t N, C, O, G;
    std::array<std::size_t, 3> in, k, stride, pad, dil;
};

static std::vector<double> reference(const ref_case& c, const std::vector<double>& x, const std::vector<double>& w,
                                     const std::vector<double>& b, shape_t* out_shape, std::size_t rank) {
    std::array<std::size_t, 3> out{};
    for (int d = 0; d < 3; ++d) out[d] = (c.in[d] + 2 * c.pad[d] - (c.dil[d] * (c.k[d] - 1) + 1)) / c.stride[d] + 1;
    const std::size_t Cg = c.C / c.G, Og = c.O / c.G;
    std::vector<double> y(c.N * c.O * out[0] * out[1] * out[2], 0.0);
    for (std::size_t n = 0; n < c.N; ++n)
    for (std::size_t o = 0; o < c.O; ++o)
    for (std::size_t od = 0; od < out[0]; ++od)
    for (std::size_t oh = 0; oh < out[1]; ++oh)
    for (std::size_t ow = 0; ow < out[2]; ++ow) {
        double acc = b.empty() ? 0.0 : b[o];
        const std::size_t g = o / Og;
        for (std::size_t cg = 0; cg < Cg; ++cg)
        for (std::size_t kd = 0; kd < c.k[0]; ++kd)
        for (std::size_t kh = 0; kh < c.k[1]; ++kh)
        for (std::size_t kw = 0; kw < c.k[2]; ++kw) {
            const long id = static_cast<long>(od * c.stride[0] + kd * c.dil[0]) - static_cast<long>(c.pad[0]);
            const long ih = static_cast<long>(oh * c.stride[1] + kh * c.dil[1]) - static_cast<long>(c.pad[1]);
            const long iw = static_cast<long>(ow * c.stride[2] + kw * c.dil[2]) - static_cast<long>(c.pad[2]);
            if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<long>(c.in[0]) || ih >= static_cast<long>(c.in[1]) ||
                iw >= static_cast<long>(c.in[2])) continue;
            const double xv = x[(((n * c.C + g * Cg + cg) * c.in[0] + static_cast<std::size_t>(id)) * c.in[1] +
                                 static_cast<std::size_t>(ih)) * c.in[2] + static_cast<std::size_t>(iw)];
            const double wv = w[(((o * Cg + cg) * c.k[0] + kd) * c.k[1] + kh) * c.k[2] + kw];
            acc += xv * wv;
        }
        y[(((n * c.O + o) * out[0] + od) * out[1] + oh) * out[2] + ow] = acc;
    }
    if (out_shape) {
        *out_shape = {c.N, c.O};
        for (std::size_t d = 3 - rank; d < 3; ++d) out_shape->push_back(out[d]);
    }
    return y;
}

/// One convolution case of rank 1, 2 or 3 (extents of unused slots are 1).
struct one_case {
    std::size_t rank;
    ref_case c;
    bool bias;
};

template<std::size_t D, class T, class Call>
static void run_case(const one_case& oc, Call call) {
    const ref_case& c = oc.c;
    shape_t xs{c.N, c.C}, ws{c.O, c.C / c.G};
    for (std::size_t d = 3 - D; d < 3; ++d) { xs.push_back(c.in[d]); ws.push_back(c.k[d]); }
    const auto x = pattern<T>(xs, 0.3), w = pattern<T>(ws, 1.1);
    const auto b = pattern<T>({c.O}, 2.0);
    shape_t expected_shape;
    const auto ref = reference(c, test::flat(x), test::flat(w), oc.bias ? test::flat(b) : std::vector<double>{},
                               &expected_shape, D);
    const tensor<T> y = call(x, w, b);
    CHECK(y.shape() == expected_shape);
    CHECK(test::close(test::flat(y), ref, std::is_same_v<T, float> ? 2e-4 : 1e-10));
}

static std::vector<one_case> cases() {
    std::vector<one_case> v;
    //                rank  N  C  O  G   in         k          stride     pad        dil
    v.push_back({1, {2, 3, 4, 1, {1, 1, 9}, {1, 1, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});
    v.push_back({1, {1, 2, 4, 1, {1, 1, 10}, {1, 1, 3}, {1, 1, 2}, {0, 0, 1}, {1, 1, 1}}, false});
    v.push_back({1, {2, 4, 4, 4, {1, 1, 11}, {1, 1, 3}, {1, 1, 1}, {0, 0, 2}, {1, 1, 2}}, true});   // depthwise, dilated
    v.push_back({1, {1, 2, 3, 1, {1, 1, 6}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});    // kernel 1
    v.push_back({1, {1, 1, 1, 1, {1, 1, 7}, {1, 1, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});    // kernel = input
    v.push_back({2, {2, 3, 4, 1, {1, 6, 7}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});
    v.push_back({2, {2, 4, 6, 2, {1, 8, 9}, {1, 3, 2}, {1, 2, 3}, {0, 1, 2}, {1, 1, 1}}, true});    // groups, mixed stride
    v.push_back({2, {1, 2, 2, 1, {1, 9, 9}, {1, 3, 3}, {1, 2, 2}, {0, 2, 2}, {1, 2, 2}}, false});   // dilation, padding
    v.push_back({2, {3, 1, 1, 1, {1, 5, 5}, {1, 5, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});
    v.push_back({3, {2, 2, 3, 1, {5, 6, 7}, {2, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}}, true});
    v.push_back({3, {1, 4, 4, 2, {6, 7, 8}, {3, 2, 3}, {2, 1, 2}, {1, 0, 1}, {1, 1, 1}}, true});
    v.push_back({3, {1, 2, 2, 1, {7, 7, 7}, {2, 2, 2}, {1, 2, 1}, {2, 1, 0}, {2, 1, 2}}, false});
    return v;
}

template<class T, class Backend>
static void values_on() {
    for (const one_case& oc : cases()) {
        const bool bias = oc.bias;
        const auto opt2 = [&](auto o) {   // fills a conv_options<D> from the case
            const std::size_t D = oc.rank;
            for (std::size_t i = 0; i < D; ++i) {
                o.stride[i] = oc.c.stride[3 - D + i];
                o.padding[i] = oc.c.pad[3 - D + i];
                o.dilation[i] = oc.c.dil[3 - D + i];
            }
            o.groups = oc.c.G;
            return o;
        };
        if (oc.rank == 1) {
            run_case<1, T>(oc, [&](const tensor<T>& x, const tensor<T>& w, const tensor<T>& b) {
                const auto o = opt2(cognitive::conv1d_options{});
                return bias ? cognitive::conv1d<Backend>(x, w, b, o) : cognitive::conv1d<Backend>(x, w, o);
            });
        } else if (oc.rank == 2) {
            run_case<2, T>(oc, [&](const tensor<T>& x, const tensor<T>& w, const tensor<T>& b) {
                const auto o = opt2(cognitive::conv2d_options{});
                return bias ? cognitive::conv2d<Backend>(x, w, b, o) : cognitive::conv2d<Backend>(x, w, o);
            });
        } else {
            run_case<3, T>(oc, [&](const tensor<T>& x, const tensor<T>& w, const tensor<T>& b) {
                const auto o = opt2(cognitive::conv3d_options{});
                return bias ? cognitive::conv3d<Backend>(x, w, b, o) : cognitive::conv3d<Backend>(x, w, o);
            });
        }
    }
}

static void values() {
    values_on<double, be::native>();
    values_on<float, be::native>();
    values_on<double, be::automatic>();
    values_on<float, be::automatic>();
    if constexpr (cfg::has_blas) {
        values_on<double, be::blas>();
        CHECK(be::last_used() == be::kind::blas);
        values_on<float, be::blas>();
    }
    if constexpr (cfg::has_onednn) {
        values_on<float, be::onednn>();
        CHECK(be::last_used() == be::kind::onednn);
    }
    // Any element type works on the default and on native.
    tensor<int> xi({{{1, 2, 3, 4}}}), wi({{{1, 1}}});
    CHECK(test::same_values(cognitive::conv1d(xi, wi), {3, 5, 7}));
    CHECK(test::same_values(cognitive::conv1d<be::native>(xi, wi), {3, 5, 7}));
}

static void defaults_and_shapes() {
    auto x = pattern<double>({3, 8, 8}, 0.1);   // no batch dimension
    auto w = pattern<double>({4, 3, 3, 3}, 0.2);
    auto y = cognitive::conv2d(x, w);
    CHECK(y.shape() == (shape_t{4, 6, 6}));
    auto yb = cognitive::conv2d(x.unsqueeze(0), w);
    CHECK(yb.shape() == (shape_t{1, 4, 6, 6}));
    CHECK(test::close(test::flat(y), test::flat(yb)));
    auto bias = pattern<double>({4}, 0.5);
    CHECK(test::close(test::flat(cognitive::conv2d(x, w, bias)),
                      test::flat(cognitive::conv2d(x, w) + bias.reshape({4, 1, 1}))));
    // The same result through every spelling.
    cognitive::conv2d_options o;
    o.padding = {1, 1};
    CHECK(cognitive::conv2d(x, w, o).shape() == (shape_t{4, 8, 8}));
    CHECK(cognitive::conv2d(x, w, bias, cognitive::conv2d_options{.padding = {1, 1}}).shape() == (shape_t{4, 8, 8}));
    // Options as a braced list, as in the README.
    CHECK(cognitive::conv2d(x, w, bias, {.stride = {2, 2}, .padding = {1, 1}}).shape() == (shape_t{4, 4, 4}));
    CHECK(cognitive::conv2d(x, w, {.dilation = {2, 2}}).shape() == (shape_t{4, 4, 4}));
    CHECK(cognitive::conv2d<be::native>(x, w, bias, {.padding = {1, 1}}).shape() == (shape_t{4, 8, 8}));
    // Empty batch: an empty output.
    CHECK(cognitive::conv2d(pattern<double>({0, 3, 8, 8}, 0.0), w).shape() == (shape_t{0, 4, 6, 6}));
}

static void layouts() {
    auto w = pattern<double>({3, 2, 3}, 0.2);
    auto big = pattern<double>({2, 5, 12}, 0.1);
    // Non-contiguous inputs: a transposed one and a strided slice agree with their copies.
    auto t = pattern<double>({12, 2}, 0.4).transpose(0, 1);                   // {2, 12}, column-major-like
    CHECK(test::close(test::flat(cognitive::conv1d(t, w)), test::flat(cognitive::conv1d(t.copy(), w))));
    auto s = big.slice(1, 1, 3);                                                // {2, 2, 12}, not packed
    CHECK(test::close(test::flat(cognitive::conv1d(s, w)), test::flat(cognitive::conv1d(s.copy(), w))));
    CHECK(test::close(test::flat(cognitive::conv1d<be::native>(s, w)), test::flat(cognitive::conv1d(s.copy(), w))));
    // A weight that is a view of the input's storage.
    auto both = pattern<double>({4, 3, 3}, 0.9);
    CHECK(test::close(test::flat(cognitive::conv1d(both.select(0, 0), both.slice(0, 1, 3))),
                      test::flat(cognitive::conv1d(both.select(0, 0).copy(), both.slice(0, 1, 3).copy()))));
}

/// d (sum(y * mask)) / d p by central differences, for the entry `i` of `p`.
template<class F>
static double numeric_grad(F loss, tensor<double>& p, std::size_t i) {
    const double h = 1e-6;
    auto data = test::flat(p);
    auto make = [&](double delta) {
        auto copy = data;
        copy[i] += delta;
        return tensor<double>::from_flat(p.shape(), copy);
    };
    return (loss(make(h)) - loss(make(-h))) / (2 * h);
}

template<class Run>
static void gradients_on(const char* label, Run run) {
    (void)label;
    // conv1d, conv2d, conv3d with stride, padding, dilation, groups and a bias.
    struct spec { std::size_t rank; shape_t xs, ws; };
    for (const spec& s : {spec{1, {2, 4, 9}, {6, 2, 3}}, spec{2, {2, 4, 6, 7}, {4, 2, 3, 2}},
                          spec{3, {1, 4, 5, 5, 6}, {2, 2, 2, 3, 2}}}) {
        auto x = pattern<double>(s.xs, 0.1);
        auto w = pattern<double>(s.ws, 0.7);
        auto b = pattern<double>({s.ws[0]}, 1.3);
        const auto probe = [&](const tensor<double>& xx, const tensor<double>& ww, const tensor<double>& bb) {
            const auto y = run(s.rank, xx, ww, bb);
            const auto mask = pattern<double>(y.shape(), 2.2);
            return (y * mask).sum();
        };
        x.set_requires_grad(true);
        w.set_requires_grad(true);
        b.set_requires_grad(true);
        probe(x, w, b).backward();
        const auto gx = test::flat(*x.grad()), gw = test::flat(*w.grad()), gb = test::flat(*b.grad());
        auto xd = x.detach(), wd = w.detach(), bd = b.detach();
        const auto item = [](const tensor<double>& t) { return test::flat(t)[0]; };
        for (std::size_t i = 0; i < gx.size(); i += 7) {
            const double n = numeric_grad([&](const tensor<double>& v) { return item(probe(v, wd, bd)); }, xd, i);
            CHECK(std::abs(n - gx[i]) < 1e-5);
        }
        for (std::size_t i = 0; i < gw.size(); i += 3) {
            const double n = numeric_grad([&](const tensor<double>& v) { return item(probe(xd, v, bd)); }, wd, i);
            CHECK(std::abs(n - gw[i]) < 1e-5);
        }
        for (std::size_t i = 0; i < gb.size(); ++i) {
            const double n = numeric_grad([&](const tensor<double>& v) { return item(probe(xd, wd, v)); }, bd, i);
            CHECK(std::abs(n - gb[i]) < 1e-5);
        }
    }
}

template<class Backend>
static auto runner() {
    return [](std::size_t rank, const tensor<double>& x, const tensor<double>& w, const tensor<double>& b) {
        if (rank == 1) {
            cognitive::conv1d_options o; o.stride = {2}; o.padding = {1}; o.dilation = {1}; o.groups = 2;
            return cognitive::conv1d<Backend>(x, w, b, o);
        }
        if (rank == 2) {
            cognitive::conv2d_options o; o.stride = {1, 2}; o.padding = {1, 0}; o.dilation = {1, 1}; o.groups = 2;
            return cognitive::conv2d<Backend>(x, w, b, o);
        }
        cognitive::conv3d_options o; o.stride = {1, 1, 2}; o.padding = {0, 1, 1}; o.dilation = {2, 1, 1}; o.groups = 2;
        return cognitive::conv3d<Backend>(x, w, b, o);
    };
}

static void gradients() {
    gradients_on("native", runner<be::native>());
    gradients_on("automatic", runner<be::automatic>());
    if constexpr (cfg::has_blas) gradients_on("blas", runner<be::blas>());
    // oneDNN is float only: its gradients are compared with native's below.
}

static void float_backends_agree() {
    // Large enough for `automatic` to pick an accelerator.
    auto make = [] {
        auto x = pattern<float>({4, 8, 32, 32}, 0.1);
        auto w = pattern<float>({16, 8, 3, 3}, 0.4);
        auto b = pattern<float>({16}, 0.9);
        x.set_requires_grad(true);
        w.set_requires_grad(true);
        b.set_requires_grad(true);
        return std::array<tensor<float>, 3>{x, w, b};
    };
    const cognitive::conv2d_options o{.padding = {1, 1}};
    struct result {
        tensor<float> y;
        std::array<std::vector<double>, 3> g;
    };
    auto run = [&](auto backend_tag) {
        using B = decltype(backend_tag);
        auto p = make();
        auto y = cognitive::conv2d<B>(p[0], p[1], p[2], o);
        tensor<float> kept = y.detach().copy();
        (y * y).sum().backward();
        return result{kept, {test::flat(*p[0].grad()), test::flat(*p[1].grad()), test::flat(*p[2].grad())}};
    };
    const result ref = run(be::native{});
    const auto compare = [&](const result& r) {
        CHECK(test::close(test::flat(r.y), test::flat(ref.y), 1e-3));
        for (int i = 0; i < 3; ++i) CHECK(test::close(r.g[i], ref.g[i], 2e-3));
    };
    compare(run(be::automatic{}));
    if constexpr (cfg::has_onednn) CHECK(be::last_used() == be::kind::onednn);
    else if constexpr (cfg::has_blas) CHECK(be::last_used() == be::kind::blas);
    if constexpr (cfg::has_blas) compare(run(be::blas{}));
    if constexpr (cfg::has_onednn) {
        compare(run(be::onednn{}));
        CHECK(be::last_used() == be::kind::onednn);
        // The run-time switches steer `automatic` only.
        be::enable_onednn(false);
        (void)cognitive::conv2d(make()[0], make()[1], o);
        CHECK(be::last_used() == (cfg::has_blas ? be::kind::blas : be::kind::native));
        be::enable_blas(false);
        (void)cognitive::conv2d(make()[0], make()[1], o);
        CHECK(be::last_used() == be::kind::native);
        be::enable_blas(true);
        be::enable_onednn(true);
    }
}

static void errors() {
    auto x = pattern<double>({2, 3, 8, 8}, 0.1);
    auto w = pattern<double>({4, 3, 3, 3}, 0.2);
    CHECK_THROWS(cognitive::conv2d(pattern<double>({3, 8}, 0.0), w), std::invalid_argument);          // rank
    CHECK_THROWS(cognitive::conv2d(x, pattern<double>({4, 3, 3}, 0.0)), std::invalid_argument);        // weight rank
    CHECK_THROWS(cognitive::conv2d(x, pattern<double>({4, 3, 0, 3}, 0.0)), std::invalid_argument);     // empty kernel
    CHECK_THROWS(cognitive::conv2d(x, pattern<double>({4, 2, 3, 3}, 0.0)), std::invalid_argument);     // channels
    CHECK_THROWS(cognitive::conv2d(x, w, cognitive::conv2d_options{.groups = 2}), std::invalid_argument);
    CHECK_THROWS(cognitive::conv2d(x, w, cognitive::conv2d_options{.groups = 0}), std::invalid_argument);
    CHECK_THROWS(cognitive::conv2d(x, w, cognitive::conv2d_options{.stride = {0, 1}}), std::invalid_argument);
    CHECK_THROWS(cognitive::conv2d(x, w, cognitive::conv2d_options{.dilation = {1, 0}}), std::invalid_argument);
    CHECK_THROWS(cognitive::conv2d(x, w, pattern<double>({3}, 0.0)), std::invalid_argument);           // bias
    CHECK_THROWS(cognitive::conv2d(pattern<double>({1, 3, 2, 2}, 0.0), w), std::invalid_argument);     // too small
    CHECK_THROWS(cognitive::conv1d(x, w), std::invalid_argument);                                      // wrong family
    // Backends that cannot run a convolution, or cannot run this element type.
    tensor<int> xi({{{1, 2, 3, 4}}}), wi({{{1, 1}}});
    if constexpr (cfg::has_blas) CHECK_THROWS(cognitive::conv1d<be::blas>(xi, wi), std::invalid_argument);
    else CHECK_THROWS(cognitive::conv1d<be::blas>(xi, wi), std::logic_error);
    if constexpr (cfg::has_onednn) CHECK_THROWS(cognitive::conv1d<be::onednn>(xi, wi), std::invalid_argument);
    else CHECK_THROWS(cognitive::conv1d<be::onednn>(xi, wi), std::logic_error);
    if constexpr (cfg::has_eigen) CHECK_THROWS(cognitive::conv2d<be::eigen>(x, w), std::invalid_argument);
    else CHECK_THROWS(cognitive::conv2d<be::eigen>(x, w), std::logic_error);
    if constexpr (cfg::has_lapack) CHECK_THROWS(cognitive::conv2d<be::lapack>(x, w), std::invalid_argument);
    else CHECK_THROWS(cognitive::conv2d<be::lapack>(x, w), std::logic_error);
    if constexpr (cfg::has_onednn) {
        CHECK_THROWS(cognitive::conv2d<be::onednn>(x, w), std::invalid_argument);                       // double
    }
}

static void no_grad_and_graph() {
    auto x = pattern<double>({1, 2, 6}, 0.1);
    auto w = pattern<double>({2, 2, 3}, 0.2);
    CHECK(!cognitive::conv1d(x, w).requires_grad());
    w.set_requires_grad(true);
    CHECK(cognitive::conv1d(x, w).requires_grad());
    {
        cognitive::autograd::no_grad_guard guard;
        CHECK(!cognitive::conv1d(x, w).requires_grad());
    }
    // Only the weight needs a gradient: the input gets none.
    cognitive::conv1d(x, w).sum().backward();
    CHECK(w.grad().has_value() && !x.grad().has_value());
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    std::printf("backends compiled in: blas=%s onednn=%s\n", cfg::has_blas ? "yes" : "no",
                cfg::has_onednn ? "yes" : "no");
    values();
    defaults_and_shapes();
    layouts();
    gradients();
    float_backends_agree();
    errors();
    no_grad_and_graph();
    return test::exit_code();
}
