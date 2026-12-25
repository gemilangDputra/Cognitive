// Checks for the losses from logits, Huber, gradient clipping, weight decay and Nesterov momentum.
#include <cognitive_learn/loss/binary_cross_entropy.hpp>
#include <cognitive_learn/loss/huber.hpp>
#include <cognitive_learn/loss/sparse_categorical_cross_entropy.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_learn/optimizer/rmsprop.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

using cognitive::tensor;
using cognitive::shape_t;
namespace loss = cognitive::learn::loss;
namespace opt = cognitive::learn::optimizer;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CHECK_THROWS(e) do { bool t = false; try { (void)(e); } catch (const std::exception&) { t = true; } CHECK(t); } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-4; }
static tensor<float> vec(std::vector<float> v, bool grad = false) {
    auto t = tensor<float>::from_flat(shape_t{v.size()}, v);
    if (grad) t.set_requires_grad(true);
    return t;
}
/// Gives `p` the gradient `g`.
static void set_grad(tensor<float>& p, std::vector<float> g) { p.zero_grad(); (p * vec(g)).sum().backward(); }

int main() {
    // Cross-entropy and BCE from logits, including large values and the gradient.
    auto z = tensor<float>::from_flat(shape_t{2, 3}, std::vector<float>{1, 2, 3, 1000, 0, -1000});
    z.set_requires_grad(true);
    auto idx = tensor<int>::from_flat(shape_t{2}, std::vector<int>{2, 0});
    auto ce = loss::sparse_categorical_cross_entropy_with_logits(z, idx);
    CHECK(near(ce.item(), 0.407606 / 2));
    ce.backward();
    CHECK(near(z.grad()->at({0, 2}), (0.665241 - 1) / 2));
    auto one_hot = tensor<float>::from_flat(shape_t{2, 3}, std::vector<float>{0, 0, 1, 1, 0, 0});
    CHECK(near(loss::categorical_cross_entropy_with_logits(z, one_hot).item(), ce.item()));
    // class dimension 0: {classes, batch}
    auto zc = tensor<float>::from_flat(shape_t{3, 2}, std::vector<float>{1, 1, 2, 2, 3, 3});
    CHECK(near(loss::sparse_categorical_cross_entropy_with_logits(zc, vec({2, 2}), loss::reduction::mean, 0).item(), 0.407606));
    CHECK_THROWS(loss::sparse_categorical_cross_entropy_with_logits(zc, vec({3, 0}), loss::reduction::mean, 0));
    CHECK_THROWS(loss::sparse_categorical_cross_entropy_with_logits(zc, vec({0.5f, 0}), loss::reduction::mean, 0));
    CHECK_THROWS(loss::sparse_categorical_cross_entropy_with_logits(zc, vec({0}), loss::reduction::mean, 0));
    CHECK(near(loss::binary_cross_entropy_with_logits(vec({0, 1000, -1000}), vec({1, 1, 0})).item(), 0.693147 / 3));

    // Huber: 0.125, 1.5 (delta 1).
    auto p = vec({0.5f, -2.0f}, true);
    auto h = loss::huber(p, vec({0, 0}), loss::reduction::sum);
    CHECK(near(h.item(), 1.625));
    h.backward();
    CHECK(near(p.grad()->at({0}), 0.5) && near(p.grad()->at({1}), -1.0));
    CHECK_THROWS(loss::huber(p, p, loss::reduction::mean, 0.0f));

    // Norm clipping: gradient (3, 4) scaled to norm 1; the stored gradient stays.
    {
        auto w = vec({0, 0}, true);
        opt::sgd<float> o({1.0f});
        o.add_param(w);
        o.set_grad_clip_norm(1.0f);
        set_grad(w, {3, 4});
        o.step();
        CHECK(near(w.at({0}), -0.6) && near(w.at({1}), -0.8));
        CHECK(near(w.grad()->at({0}), 3));
        set_grad(w, {std::numeric_limits<float>::infinity(), 0});
        o.step();                                   // skipped
        CHECK(near(w.at({0}), -0.6));
        o.set_grad_clip_value(2.0f);
        set_grad(w, {3, -1});
        o.step();
        CHECK(near(w.at({0}), -2.6) && near(w.at({1}), 0.2));
        CHECK_THROWS(o.set_grad_clip_norm(0.0f));
    }
    // SGD weight decay + Nesterov: p=1, g=1, wd=0.1, mu=0.9 -> g=1.1, v=1.1, step 1.1 + 0.99.
    {
        auto w = vec({1}, true);
        opt::sgd<float> o({0.1f, 0.9f, 0.1f, true});
        o.add_param(w);
        set_grad(w, {1});
        o.step();
        CHECK(near(w.at({0}), 1 - 0.1 * 2.09));

        std::stringstream file;
        o.save(file);
        auto w2 = vec({1}, true);
        opt::sgd<float> other({0.5f, 0.9f});
        other.add_param(w2);
        other.load(file);
        CHECK(other.config().nesterov && near(other.config().weight_decay, 0.1));
        CHECK_THROWS(opt::sgd<float>({0.1f, 0.0f, 0.0f, true}));
        CHECK_THROWS(opt::sgd<float>({0.1f, 0.0f, -1.0f}));
    }
    // RMSprop weight decay: g = 0 + 0.5 * 2 = 1; s = 0.01; p = 2 - 0.01 * 1 / 0.1.
    {
        auto w = vec({2}, true);
        opt::rmsprop<float> o({0.01f, 0.99f, 1e-8f, 0.5f});
        o.add_param(w);
        set_grad(w, {0});
        o.step();
        CHECK(near(w.at({0}), 1.9));
        CHECK_THROWS(opt::rmsprop<float>({0.01f, 0.99f, 1e-8f, -1.0f}));
    }
    // Adam accepts clipping.
    {
        auto w = vec({0}, true);
        opt::adam<float> o({0.1f});
        o.add_param(w);
        o.set_grad_clip_value(1.0f);
        set_grad(w, {5});
        o.step();
        CHECK(near(w.at({0}), -0.1));
    }

    if (failures == 0) std::printf("extras checks passed\n");
    else std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
