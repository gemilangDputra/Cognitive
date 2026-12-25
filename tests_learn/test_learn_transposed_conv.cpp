// Transposed and pointwise convolution against a direct reference.
#include <cognitive_learn/functional/transposed_conv.hpp>
#include <cognitive_learn/nn/layers/transposed_conv.hpp>
#include <cognitive_learn/text/token_id.hpp>   // read_flat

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

static std::vector<float> flat(const tensor<float>& t) { return cognitive::learn::text::read_flat(t); }
static bool same(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-3f) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (!(std::fabs(a[i] - b[i]) <= tol)) return false;
    return true;
}
static tensor<float> make(shape_t shape, float scale, bool grad = false) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(scale * static_cast<float>(i + 1));
    auto t = tensor<float>::from_flat(shape, v);
    if (grad) t.set_requires_grad(true);
    return t;
}
/// The definition: every input value scatters its kernel into the output.
static std::vector<float> reference(const tensor<float>& x, const tensor<float>& w, const tensor<float>& bias,
                                    std::size_t s, std::size_t p, std::size_t op, std::size_t d, std::size_t g) {
    const auto n = x.shape()[0], cin = x.shape()[1], h = x.shape()[2], wd = x.shape()[3];
    const auto og = w.shape()[1], k = w.shape()[2], cout = og * g, ig = cin / g;
    const long oh = static_cast<long>((h - 1) * s + d * (k - 1) + op + 1 - 2 * p);
    const long ow = static_cast<long>((wd - 1) * s + d * (k - 1) + op + 1 - 2 * p);
    std::vector<float> y(n * cout * oh * ow);
    for (std::size_t i = 0; i < y.size(); ++i) y[i] = bias.at({(i / (oh * ow)) % cout});
    for (std::size_t b = 0; b < n; ++b)
    for (std::size_t c = 0; c < cin; ++c)
    for (std::size_t i = 0; i < h; ++i)
    for (std::size_t j = 0; j < wd; ++j)
    for (std::size_t o = 0; o < og; ++o)
    for (std::size_t a = 0; a < k; ++a)
    for (std::size_t e = 0; e < k; ++e) {
        const long r = static_cast<long>(i * s + a * d) - static_cast<long>(p);
        const long q = static_cast<long>(j * s + e * d) - static_cast<long>(p);
        if (r < 0 || q < 0 || r >= oh || q >= ow) continue;
        const std::size_t out_c = (c / ig) * og + o;
        y[((b * cout + out_c) * oh + r) * ow + q] += x.at({b, c, i, j}) * w.at({c, o, a, e});
    }
    return y;
}

int main() {
    int cases = 0;
    for (std::size_t k : {1, 3, 4})
    for (std::size_t s : {1, 2, 3})
    for (std::size_t p : {0, 1})
    for (std::size_t op = 0; op < s; ++op)
    for (std::size_t d : {1, 2})
    for (std::size_t g : {1, 2}) {
        if (2 * p >= d * (k - 1) + op + 1) continue;
        ++cases;
        const auto x = make({2, 4, 3, 5}, 0.31f);
        const auto w = make({4, 2, k, k}, 0.17f);
        const auto b = make({2 * g}, 0.7f);
        const auto want = reference(x, w, b, s, p, op, d, g);
        CHECK(same(flat(F::transposed_conv2d<backend::native>(x, w, b, s, p, op, d, g)), want));
        CHECK(same(flat(F::transposed_conv2d(x, w, b, s, p, op, d, g)), want));
#if COGNITIVE_HAS_ONEDNN
        CHECK(same(flat(F::transposed_conv2d<backend::onednn>(x, w, b, s, p, op, d, g)), want));
#endif
    }
    std::printf("%d cases\n", cases);

    // Gradients against central differences (the op is linear in each operand).
    auto x = make({2, 4, 3, 3}, 0.31f, true), w = make({4, 2, 3, 3}, 0.17f, true), b = make({4}, 0.7f, true);
    const auto run = [](const tensor<float>& a, const tensor<float>& k, const tensor<float>& c) {
        return F::transposed_conv2d<backend::native>(a, k, c, 2, 1, 1, 1, 2);
    };
    const auto weights = make(run(x, w, b).shape(), 1.3f);
    (run(x, w, b) * weights).sum().backward();
    const auto numeric = [&](int which) {
        const tensor<float>* src = which == 0 ? &x : which == 1 ? &w : &b;
        const auto base = flat(*src);
        std::vector<float> g(base.size());
        for (std::size_t i = 0; i < base.size(); ++i) {
            const auto at = [&](float delta) {
                auto v = base;
                v[i] += delta;
                const auto t = tensor<float>::from_flat(src->shape(), v);
                const auto y = which == 0 ? run(t, w, b) : which == 1 ? run(x, t, b) : run(x, w, t);
                return (y * weights).sum().item();
            };
            g[i] = (at(0.5f) - at(-0.5f));
        }
        return g;
    };
    CHECK(same(flat(*x.grad()), numeric(0), 1e-2f));
    CHECK(same(flat(*w.grad()), numeric(1), 1e-2f));
    CHECK(same(flat(*b.grad()), numeric(2), 1e-2f));
#if COGNITIVE_HAS_ONEDNN
    {
        auto x2 = make({2, 4, 3, 3}, 0.31f, true), w2 = make({4, 2, 3, 3}, 0.17f, true), b2 = make({4}, 0.7f, true);
        (F::transposed_conv2d<backend::onednn>(x2, w2, b2, 2, 1, 1, 1, 2) * weights).sum().backward();
        CHECK(same(flat(*x.grad()), flat(*x2.grad())));
        CHECK(same(flat(*w.grad()), flat(*w2.grad())));
        CHECK(same(flat(*b.grad()), flat(*b2.grad())));
    }
#endif

    CHECK(F::transposed_conv1d(make({3, 5}, 0.1f), make({3, 2, 4}, 0.2f), 2, 1).shape() == (shape_t{2, 10}));
    CHECK(F::transposed_conv3d(make({1, 2, 2, 2, 2}, 0.1f), make({2, 3, 2, 2, 2}, 0.2f), 2).shape() == (shape_t{1, 3, 4, 4, 4}));
    CHECK(F::pointwise_conv2d(make({1, 3, 4, 4}, 0.1f), make({5, 3}, 0.2f)).shape() == (shape_t{1, 5, 4, 4}));
    CHECK_THROWS(F::transposed_conv1d(make({3, 5}, 0.1f), make({3, 2, 4}, 0.2f), 1, 0, 1));
    CHECK_THROWS(F::pointwise_conv2d(make({1, 3, 4, 4}, 0.1f), make({5, 3, 3, 3}, 0.2f)));

    nn::transposed_conv2d<float> up(4, 2, 3, 2, 1, 1);
    nn::pointwise_conv2d<float> pw(4, 7);
    const auto in = make({2, 4, 5, 5}, 0.3f);
    CHECK(up(in).shape() == (shape_t{2, 2, 10, 10}));
    CHECK(pw(in).shape() == (shape_t{2, 7, 5, 5}));
    pw(in).sum().backward();
    for (auto* param : pw.parameters()) CHECK(param->grad());
    CHECK(nn::transposed_conv1d<float>(3, 2, 2, 2)(make({3, 4}, 0.1f)).shape() == (shape_t{2, 8}));

    if (failures == 0) std::printf("transposed conv checks passed\n");
    else std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
