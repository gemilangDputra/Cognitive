#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_learn/optimizer/rmsprop.hpp>
#include <cognitive_learn/optimizer/is_optimizer.hpp>
#include <cognitive_learn/nn/trainer.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

using cognitive::tensor;
namespace opt = cognitive::learn::optimizer;
namespace nn = cognitive::learn::nn;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
static bool is_near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) < tol; }

// Concepts: every optimizer satisfies the library check and the trainer's duck-typed check.
static_assert(opt::is_optimizer<opt::sgd<float>>);
static_assert(opt::is_optimizer<opt::adam<float>>);
static_assert(opt::is_optimizer<opt::rmsprop<float>>);
static_assert(!opt::is_optimizer<int>);
static_assert(opt::built_on_optimizer_base<opt::sgd<float>>);

// `is_optimizer` asks what a type does, not what it derives from.
struct hand_made_optimizer {
    using value_type = float;
    using config_type = opt::sgd_config<float>;
    void add_param(tensor<float>&) {}
    void step() {}
    void zero_grad() {}
};
static_assert(opt::is_optimizer<hand_made_optimizer>);
static_assert(!opt::built_on_optimizer_base<hand_made_optimizer>);
struct missing_zero_grad {
    using value_type = float;
    using config_type = opt::sgd_config<float>;
    void add_param(tensor<float>&) {}
    void step() {}
};
static_assert(!opt::is_optimizer<missing_zero_grad>);
static_assert(nn::optimizer_like<opt::sgd<float>, float>);
static_assert(nn::optimizer_like<opt::adam<float>, float>);
static_assert(nn::optimizer_like<opt::rmsprop<float>, float>);
static_assert(!nn::optimizer_like<int, float>);

// Gradient signal for one scalar parameter p: loss = sum(p * k), so dLoss/dp = k.
static void backward_with_grad(tensor<float>& p, float k) {
    tensor<float> kt = tensor<float>::full(cognitive::shape_t{1}, k);
    (p * kt).sum().backward();
}

// Scalar reference implementations of the documented rules, used as the expected values.
struct ref_sgd {
    double lr, mu, v = 0.0;
    double step(double p, double g) { v = mu * v + g; return p - lr * v; }
};
struct ref_adam {
    double lr, b1, b2, eps, wd;
    double m = 0.0, v = 0.0;
    int t = 0;
    double step(double p, double g) {
        ++t;
        p *= (1.0 - lr * wd);
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        double mhat = m / (1.0 - std::pow(b1, t));
        double vhat = v / (1.0 - std::pow(b2, t));
        return p - lr * mhat / (std::sqrt(vhat) + eps);
    }
};
struct ref_rmsprop {
    double lr, alpha, eps, s = 0.0;
    double step(double p, double g) {
        s = alpha * s + (1.0 - alpha) * g * g;
        return p - lr * g / (std::sqrt(s) + eps);
    }
};

// Gradients that change sign and size, so the test does not hide a rule that only works for one value.
static const std::vector<float> grads = {2.0f, -1.0f, 0.5f, 0.5f, 3.0f, -0.25f};

// Runs the optimizer for every gradient in `grads`, checking the parameter against the reference after each step.
template<class Optimizer, class Ref>
void check_against_reference(Optimizer& optimizer, Ref& ref, const char* name) {
    tensor<float> p = tensor<float>::full(cognitive::shape_t{1}, 1.0f);
    p.set_requires_grad(true);
    optimizer.add_param(p);
    double expected = 1.0;
    for (std::size_t i = 0; i < grads.size(); ++i) {
        optimizer.zero_grad();
        backward_with_grad(p, grads[i]);
        optimizer.step();
        expected = ref.step(expected, grads[i]);
        if (!is_near(p.at({0}), expected, 1e-4)) {
            std::printf("  %s step %zu: got %.7f, expected %.7f\n", name, i, p.at({0}), expected);
            CHECK(false);
        }
    }
}

int main() {
    // SGD without momentum: p <- p - lr * g
    {
        opt::sgd<float> o(opt::sgd_config<float>{0.1f, 0.0f});
        ref_sgd r{0.1, 0.0};
        check_against_reference(o, r, "sgd");
    }
    // SGD with momentum: v <- mu v + g, p <- p - lr v
    {
        opt::sgd<float> o(opt::sgd_config<float>{0.1f, 0.9f});
        ref_sgd r{0.1, 0.9};
        check_against_reference(o, r, "sgd+momentum");
    }
    // Adam: plain (no weight decay)
    {
        opt::adam<float> o(opt::adam_config<float>{0.05f, 0.9f, 0.999f, 1e-8f, 0.0f});
        ref_adam r{0.05, 0.9, 0.999, 1e-8, 0.0};
        check_against_reference(o, r, "adam");
    }
    // AdamW: decoupled weight decay applied before the step
    {
        opt::adam<float> o(opt::adam_config<float>{0.05f, 0.9f, 0.999f, 1e-8f, 0.1f});
        ref_adam r{0.05, 0.9, 0.999, 1e-8, 0.1};
        check_against_reference(o, r, "adamw");
    }
    // RMSprop
    {
        opt::rmsprop<float> o(opt::rmsprop_config<float>{0.05f, 0.99f, 1e-8f});
        ref_rmsprop r{0.05, 0.99, 1e-8};
        check_against_reference(o, r, "rmsprop");
    }

    // A parameter without a gradient is left unchanged by step().
    {
        opt::sgd<float> o(opt::sgd_config<float>{0.1f, 0.0f});
        tensor<float> p = tensor<float>::full(cognitive::shape_t{1}, 1.0f);
        p.set_requires_grad(true);
        o.add_param(p);
        o.step();
        CHECK(is_near(p.at({0}), 1.0));
    }

    // zero_grad clears the gradient, so a second backward does not add to the first.
    {
        opt::sgd<float> o(opt::sgd_config<float>{0.1f, 0.0f});
        tensor<float> p = tensor<float>::full(cognitive::shape_t{1}, 1.0f);
        p.set_requires_grad(true);
        o.add_param(p);
        backward_with_grad(p, 2.0f);
        o.zero_grad();
        auto g = p.grad();
        CHECK(!g || is_near(g->at({0}), 0.0));
        backward_with_grad(p, 3.0f);
        CHECK(p.grad().has_value() && is_near(p.grad()->at({0}), 3.0));
    }

    if (failures == 0) std::printf("optimizer checks passed\n");
    else std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
