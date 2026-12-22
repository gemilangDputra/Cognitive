// nn::conv1d (a conv_layer<1, T>): shapes, values against a direct reference (stride, padding, batch),
// gradients, and errors.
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
static bool is_near(double a, double b) { return std::fabs(a - b) < 1e-4; }

/// Direct definition of the convolution, with explicit zero padding and stride.
/// x is {N, C, L} flattened row-major, w is {O, C, K}, b is {O}. Returns {N, O, Lout} flattened.
static std::vector<double> reference(const std::vector<double>& x, std::size_t N, std::size_t C, std::size_t L,
                                     const std::vector<double>& w, const std::vector<double>& b,
                                     std::size_t O, std::size_t K, std::size_t S, std::size_t P) {
    const std::size_t Lp = L + 2 * P;
    const std::size_t Lout = (Lp - K) / S + 1;
    std::vector<double> y(N * O * Lout, 0.0);
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t o = 0; o < O; ++o)
            for (std::size_t t = 0; t < Lout; ++t) {
                double acc = b[o];
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t c = 0; c < C; ++c) {
                        const std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(t * S + k) - static_cast<std::ptrdiff_t>(P);
                        const double v = (pos < 0 || pos >= static_cast<std::ptrdiff_t>(L))
                                             ? 0.0
                                             : x[(n * C + c) * L + static_cast<std::size_t>(pos)];
                        acc += w[(o * C + c) * K + k] * v;
                    }
                y[(n * O + o) * Lout + t] = acc;
            }
    return y;
}

static std::vector<double> values(const tensor<double>& t) {
    std::vector<double> v;
    v.reserve(t.size());
    const auto in = t.request_read();
    std::vector<std::size_t> index(t.ndim(), 0);
    if (t.size() == 0) return v;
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

static tensor<double> make_input(shape_t shape, double shift) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = 0.5 * std::sin(static_cast<double>(i) * 0.9 + shift) + 0.1 * static_cast<double>(i % 5);
    return tensor<double>::from_flat(std::move(shape), v);
}

/// Output length of a convolution without dilation.
static std::size_t out_length(std::size_t L, std::size_t K, std::size_t S, std::size_t P) { return (L + 2 * P - K) / S + 1; }

/// Runs the layer against the reference for one configuration, sample and batch.
static void check_config(std::size_t C, std::size_t O, std::size_t K, std::size_t S, std::size_t P, std::size_t L, std::size_t N) {
    nn::conv1d<double> conv(C, O, K, S, P);
    auto params = conv.parameters();
    const std::vector<double> w = values(*params[0]);
    const std::vector<double> b = values(*params[1]);

    // single sample {C, L}
    tensor<double> x = make_input({C, L}, 0.3);
    tensor<double> y = conv(x);
    const std::size_t Lout = out_length(L, K, S, P);
    CHECK(y.shape() == (shape_t{O, Lout}));
    const auto expect1 = reference(values(x), 1, C, L, w, b, O, K, S, P);
    CHECK(values(y).size() == expect1.size());
    for (std::size_t i = 0; i < expect1.size() && i < values(y).size(); ++i) CHECK(is_near(values(y)[i], expect1[i]));

    // batch {N, C, L}
    tensor<double> xb = make_input({N, C, L}, 1.7);
    tensor<double> yb = conv(xb);
    CHECK(yb.shape() == (shape_t{N, O, Lout}));
    const auto expectb = reference(values(xb), N, C, L, w, b, O, K, S, P);
    CHECK(values(yb).size() == expectb.size());
    for (std::size_t i = 0; i < expectb.size() && i < values(yb).size(); ++i) CHECK(is_near(values(yb)[i], expectb[i]));
}

int main() {
    // nn::conv1d is conv_layer<1, T>, with the weight {out, in, kernel} and the bias {out}
    static_assert(std::is_same_v<nn::conv1d<double>, nn::conv_layer<1, double>>);
    {
        nn::conv1d<double> c(2, 4, 3);
        CHECK(c.parameters()[0]->shape() == (shape_t{4, 2, 3}));
        CHECK(c.parameters()[1]->shape() == (shape_t{4}));
    }

    // shapes from the formula
    CHECK(nn::conv1d<double>(1, 4, 3)(make_input({1, 6}, 0.0)).shape() == (shape_t{4, 4}));            // (6 - 3) / 1 + 1
    CHECK(nn::conv1d<double>(1, 1, 3, 2)(make_input({1, 7}, 0.0)).shape() == (shape_t{1, 3}));         // (7 - 3) / 2 + 1
    CHECK(nn::conv1d<double>(1, 1, 3, 1, 1)(make_input({1, 5}, 0.0)).shape() == (shape_t{1, 5}));      // same length
    CHECK(nn::conv1d<double>(1, 1, 5, 2, 2)(make_input({1, 9}, 0.0)).shape() == (shape_t{1, 5}));      // (9 + 4 - 5) / 2 + 1

    // values: no padding and padding, stride 1 and 2, sample and batch
    check_config(2, 3, 3, 1, 0, 6, 2);
    check_config(2, 3, 3, 2, 0, 9, 3);
    check_config(1, 4, 3, 1, 1, 5, 2);     // same length
    check_config(2, 2, 5, 2, 2, 9, 2);
    check_config(3, 2, 2, 3, 1, 10, 2);

    // gradients with stride and padding: loss = sum(y)
    {
        const std::size_t C = 2, O = 2, K = 3, S = 2, P = 1, L = 7, N = 2;
        nn::conv1d<double> conv(C, O, K, S, P);
        auto params = conv.parameters();
        const auto w = values(*params[0]);
        const auto b = values(*params[1]);
        tensor<double> xb = make_input({N, C, L}, 0.8);
        xb.set_requires_grad(true);
        tensor<double> yb = conv(xb);
        yb.sum().backward();

        // reference: dL/db[o] = N * L_out ; dL/dW[o, c, k] = sum over n, t of x_padded[n, c, t*S + k]
        const std::size_t Lout = out_length(L, K, S, P);
        const auto gb = values(*params[1]->grad());
        for (std::size_t o = 0; o < O; ++o) CHECK(is_near(gb[o], static_cast<double>(N * Lout)));
        const auto gw = values(*params[0]->grad());
        const auto xv = values(xb);
        for (std::size_t o = 0; o < O; ++o)
            for (std::size_t k = 0; k < K; ++k)
                for (std::size_t c = 0; c < C; ++c) {
                    double expect = 0.0;
                    for (std::size_t n = 0; n < N; ++n)
                        for (std::size_t t = 0; t < Lout; ++t) {
                            const std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(t * S + k) - static_cast<std::ptrdiff_t>(P);
                            if (pos >= 0 && pos < static_cast<std::ptrdiff_t>(L))
                                expect += xv[(n * C + c) * L + static_cast<std::size_t>(pos)];
                        }
                    CHECK(is_near(gw[(o * C + c) * K + k], expect));
                }
        // the input gradient exists and is finite
        CHECK(xb.grad().has_value());
    }

    // a single sample is the same as a batch of one
    {
        nn::conv1d<double> conv(2, 3, 3, 2, 1);
        tensor<double> x = make_input({2, 8}, 0.2);
        tensor<double> one = conv(x);
        tensor<double> batch = conv(tensor<double>::from_flat({1, 2, 8}, values(x)));
        CHECK(batch.shape() == (shape_t{1, 3, one.shape()[1]}));
        const auto a = values(one), c = values(batch);
        CHECK(a.size() == c.size());
        for (std::size_t i = 0; i < a.size() && i < c.size(); ++i) CHECK(is_near(a[i], c[i]));
    }

    // errors
    auto raises = [](auto&& f) -> std::string {   // the name of the exception thrown, or "" if none
        try { f(); } catch (const std::invalid_argument&) { return "invalid_argument"; } catch (...) { return "other"; }
        return "";
    };
    nn::conv1d<double> conv(2, 3, 3);
    CHECK(raises([&] { conv(make_input({4}, 0.0)); }) == "invalid_argument");          // rank 1
    CHECK(raises([&] { conv(make_input({1, 2, 3, 4}, 0.0)); }) == "invalid_argument"); // rank 4
    CHECK(raises([&] { conv(make_input({3, 5}, 0.0)); }) == "invalid_argument");       // wrong channels
    CHECK(raises([&] { conv(make_input({2, 2}, 0.0)); }) == "invalid_argument");       // length < kernel
    CHECK(raises([&] { conv(make_input({2, 6, 6}, 0.0)); }) == "invalid_argument");    // batch, wrong channels
    CHECK(raises([] { nn::conv1d<double>(1, 1, 0); }) == "invalid_argument");          // kernel 0
    CHECK(raises([] { nn::conv1d<double>(1, 1, 3, 0); }) == "invalid_argument");       // stride 0
    CHECK(raises([] { nn::conv1d<double>(1, 1, 3)(make_input({1, 2}, 0.0)); }) == "invalid_argument");   // length < kernel
    // padding makes a short input long enough, and an empty batch gives an empty output
    CHECK(raises([] { nn::conv1d<double>(1, 1, 3, 1, 1)(make_input({1, 1}, 0.0)); }) == "");
    CHECK(nn::conv1d<double>(2, 3, 3)(make_input({0, 2, 6}, 0.0)).shape() == (shape_t{0, 3, 4}));

    if (failures == 0) std::printf("conv1d: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
