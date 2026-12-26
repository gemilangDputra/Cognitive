// L1, NLL, KL divergence, cosine embedding and contrastive loss: hand values, gradients, errors.
#include <cognitive_learn/loss/contrastive.hpp>
#include <cognitive_learn/loss/cosine_embedding.hpp>
#include <cognitive_learn/loss/kl_divergence.hpp>
#include <cognitive_learn/loss/l1.hpp>
#include <cognitive_learn/loss/nll.hpp>
#include <cognitive/tensor/tensor.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace loss = cognitive::learn::loss;

static bool is_near(double a, double b, double tol = 1e-4) { return std::fabs(a - b) < tol; }
static tensor<double> make(shape_t s, std::vector<double> v) { return tensor<double>::from_flat(s, v); }

// Compares backward() of `f` with central differences, element by element.
template<class F>
static void check_gradient(const shape_t& s, std::vector<double> v, F f) {
    auto x = make(s, v);
    x.set_requires_grad(true);
    f(x).backward();
    const auto g = *x.grad();
    const double h = 1e-6;
    for (std::size_t i = 0; i < v.size(); ++i) {
        auto plus = v, minus = v;
        plus[i] += h;
        minus[i] -= h;
        const double numeric = (f(make(s, plus)).item() - f(make(s, minus)).item()) / (2 * h);
        CHECK(is_near(g.at({i / s[1], i % s[1]}), numeric, 1e-5));
    }
}

int main() {
    const auto red = loss::reduction::mean;
    const auto a = make({2, 2}, {1, 2, 3, 4});
    const auto b = make({2, 2}, {2, 2, 1, 4});
    CHECK(is_near(loss::l1(a, b).item(), 0.75));

    // NLL: picks -log p of the true class.
    const auto lp = make({2, 3}, {std::log(0.7), std::log(0.2), std::log(0.1), std::log(0.1), std::log(0.3), std::log(0.6)});
    const auto idx = tensor<int>::from_flat(shape_t{2}, std::vector<int>{0, 2});
    CHECK(is_near(loss::nll(lp, idx).item(), 0.4338));
    const auto with_inf = make({1, 2}, {0.0, -std::numeric_limits<double>::infinity()});
    CHECK(loss::nll(with_inf, tensor<int>::from_flat(shape_t{1}, std::vector<int>{0})).item() == 0.0);

    // KL: 0.5*log(0.5/0.25) + 0.5*log(0.5/0.75) = 0.14384; a zero target adds nothing.
    const auto q = make({1, 2}, {0.25, 0.75});
    const auto p = make({1, 2}, {0.5, 0.5});
    CHECK(is_near(loss::kl_divergence(q, p).item(), 0.14384));
    CHECK(is_near(loss::kl_divergence(q, make({1, 2}, {0.0, 1.0})).item(), -std::log(0.75)));
    CHECK(is_near(loss::kl_divergence_with_logits(make({1, 2}, {std::log(0.25), std::log(0.75)}), p).item(), 0.14384));

    // Cosine: pair 0 is orthogonal (similar: 1), pair 1 is parallel (dissimilar: 1 - margin 0.5).
    const auto x1 = make({2, 2}, {1, 0, 1, 1});
    const auto x2 = make({2, 2}, {0, 1, 2, 2});
    const auto y = make({2}, {1, -1});
    CHECK(is_near(loss::cosine_embedding(x1, x2, y, red, 0.5).item(), 0.75));
    // Columns layout: classes in dimension 0.
    const auto c1 = make({2, 2}, {1, 1, 0, 1});
    const auto c2 = make({2, 2}, {0, 2, 1, 2});
    CHECK(is_near(loss::cosine_embedding(c1, c2, y, red, 0.5, 0).item(), 0.75));

    // Contrastive: distances sqrt(2) each. similar: 2; dissimilar with margin 2: (2 - sqrt 2)^2.
    const auto z = make({2}, {1, 0});
    const double expected = (2.0 + std::pow(2.0 - std::sqrt(2.0), 2)) / 2;
    CHECK(is_near(loss::contrastive(x1, x2, z, red, 2.0).item(), expected));

    const std::vector<double> v{0.3, -0.7, 1.2, 0.5};
    const auto other = make({2, 2}, {0.9, 0.1, 0.4, -0.2});
    check_gradient({2, 2}, v, [&](const tensor<double>& t) { return loss::cosine_embedding(t, other, y, red, -0.9); });
    check_gradient({2, 2}, v, [&](const tensor<double>& t) { return loss::contrastive(t, other, z, red, 3.0); });
    check_gradient({2, 2}, v, [&](const tensor<double>& t) { return loss::kl_divergence_with_logits(t, make({2, 2}, {0.2, 0.8, 0.6, 0.4})); });
    check_gradient({2, 2}, v, [&](const tensor<double>& t) { return loss::nll(t, tensor<int>::from_flat(shape_t{2}, std::vector<int>{0, 1})); });

    // Identical dissimilar pair: the gradient stays finite.
    auto same = make({1, 2}, {1, 1});
    same.set_requires_grad(true);
    loss::contrastive(same, make({1, 2}, {1, 1}), make({1}, {0})).backward();
    CHECK(std::isfinite(same.grad()->at({0, 0})));

    bool bad_target = false;
    try { loss::cosine_embedding(x1, x2, make({2}, {1, 0})); }
    catch (const std::invalid_argument&) { bad_target = true; }
    CHECK(bad_target);
    bool bad_shape = false;
    try { loss::contrastive(x1, x2, make({3}, {1, 0, 1})); }
    catch (const std::invalid_argument&) { bad_shape = true; }
    CHECK(bad_shape);
    return test::exit_code();
}
