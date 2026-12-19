// conv2d / conv3d layers: shapes, parity with the core ops, gradients, options, and invalid arguments.
#include <cognitive_learn/nn/layers/conv_nd.hpp>
#include <cognitive/log/report.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using cognitive::shape_t;
using cognitive::tensor;
namespace nn = cognitive::learn::nn;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

static std::vector<double> values(const tensor<double>& t) {
    std::vector<double> v;
    const auto in = t.request_read();
    if (t.size() == 0) return v;
    std::vector<std::size_t> index(t.ndim(), 0);
    for (;;) {
        std::size_t at = t.offset();
        for (std::size_t d = 0; d < index.size(); ++d) at += index[d] * t.stride()[d];
        v.push_back(in.data()[at]);
        std::size_t d = index.size();
        for (;;) {
            if (d == 0) return v;
            --d;
            if (++index[d] < t.shape()[d]) break;
            index[d] = 0;
        }
    }
}

static bool same(const tensor<double>& a, const tensor<double>& b) {
    if (a.shape() != b.shape()) return false;
    const auto x = values(a), y = values(b);
    for (std::size_t i = 0; i < x.size(); ++i) if (std::fabs(x[i] - y[i]) > 1e-9) return false;
    return true;
}

static tensor<double> pattern(shape_t shape) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<double>(i) * 0.37);
    return tensor<double>::from_flat(std::move(shape), v);
}

static std::string raises(auto&& f) {
    try { f(); } catch (const std::invalid_argument&) { return "invalid_argument"; } catch (...) { return "other"; }
    return "";
}

static void conv2d_layer() {
    nn::conv2d<double> c(3, 6, 3, 2, 1);   // stride 2, padding 1, the same in both dimensions
    auto params = c.parameters();
    CHECK(params.size() == 2);
    CHECK(params[0]->shape() == (shape_t{6, 3, 3, 3}));
    CHECK(params[1]->shape() == (shape_t{6}));

    const auto x = pattern({2, 3, 8, 9});
    const auto y = c(x);
    CHECK(y.shape() == (shape_t{2, 6, 4, 5}));
    cognitive::conv2d_options o;
    o.stride = {2, 2};
    o.padding = {1, 1};
    CHECK(same(y, cognitive::conv2d(x, *params[0], *params[1], o)));
    CHECK(c(pattern({3, 8, 9})).shape() == (shape_t{6, 4, 5}));   // one sample

    // Both parameters get a gradient.
    y.sum().backward();
    CHECK(params[0]->grad().has_value() && params[0]->grad()->shape() == params[0]->shape());
    CHECK(params[1]->grad().has_value() && params[1]->grad()->shape() == params[1]->shape());
    // The bias gradient of a plain sum is the number of output positions of each channel.
    CHECK(std::fabs(values(*params[1]->grad())[0] - 2 * 4 * 5) < 1e-9);

    // Per-dimension options and groups.
    nn::conv2d<double> d(4, 8, {3, 2}, {1, 2}, {1, 0}, {1, 1}, 2);
    CHECK(d.parameters()[0]->shape() == (shape_t{8, 2, 3, 2}));
    CHECK(d(pattern({1, 4, 6, 7})).shape() == (shape_t{1, 8, 6, 3}));
    CHECK(d.groups() == 2 && d.kernel()[0] == 3 && d.stride()[1] == 2);
}

static void conv3d_layer() {
    nn::conv3d<double> c(2, 4, 3, 1, 1);
    const auto x = pattern({2, 2, 5, 6, 7});
    const auto y = c(x);
    CHECK(y.shape() == (shape_t{2, 4, 5, 6, 7}));
    auto params = c.parameters();
    CHECK(params[0]->shape() == (shape_t{4, 2, 3, 3, 3}));
    cognitive::conv3d_options o;
    o.padding = {1, 1, 1};
    CHECK(same(y, cognitive::conv3d(x, *params[0], *params[1], o)));
    y.sum().backward();
    CHECK(params[0]->grad().has_value());
}

static void conv1d_is_conv_layer() {
    // nn::conv1d is conv_layer<1, T>: weight {out, in, kernel}, bias {out}, the same result as the core op.
    static_assert(std::is_same_v<nn::conv1d<double>, nn::conv_layer<1, double>>);
    nn::conv1d<double> c(3, 5, 4, 2, 1);
    auto params = c.parameters();
    CHECK(params[0]->shape() == (shape_t{5, 3, 4}));
    CHECK(params[1]->shape() == (shape_t{5}));
    const auto x = pattern({2, 3, 11});
    cognitive::conv1d_options o;
    o.stride = {2};
    o.padding = {1};
    CHECK(same(c(x), cognitive::conv1d(x, *params[0], *params[1], o)));
}

static void conv1d_as_conv_layer() {
    nn::conv_layer<1, double> c(2, 4, 3, 1, 1, 2, 2);   // dilation 2, groups 2
    CHECK(c.parameters()[0]->shape() == (shape_t{4, 1, 3}));
    CHECK(c(pattern({3, 2, 10})).shape() == (shape_t{3, 4, 8}));   // 10 + 2 - (2 * 2 + 1) + 1
}

static void errors() {
    CHECK(raises([] { nn::conv2d<double>(3, 6, 0); }) == "invalid_argument");            // kernel 0
    CHECK(raises([] { nn::conv2d<double>(3, 6, 3, 0); }) == "invalid_argument");         // stride 0
    CHECK(raises([] { nn::conv2d<double>(3, 6, 3, 1, 0, 1, 2); }) == "invalid_argument");  // groups do not divide 3
    nn::conv2d<double> c(3, 6, 3);
    CHECK(raises([&] { c(pattern({3, 8})); }) == "invalid_argument");                    // rank
    CHECK(raises([&] { c(pattern({2, 8, 8})); }) == "invalid_argument");                 // channels
    CHECK(raises([&] { c(pattern({3, 2, 2})); }) == "invalid_argument");                 // smaller than the kernel
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    conv2d_layer();
    conv3d_layer();
    conv1d_is_conv_layer();
    conv1d_as_conv_layer();
    errors();
    if (failures == 0) std::puts("all checks passed");
    return failures == 0 ? 0 : 1;
}
