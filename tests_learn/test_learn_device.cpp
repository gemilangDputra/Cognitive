// Losses and optimizers on OpenCL tensors against the same work on the CPU. Skips when there is no device.
#include <cognitive_learn/loss/binary_cross_entropy.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/loss/contrastive.hpp>
#include <cognitive_learn/loss/cosine_embedding.hpp>
#include <cognitive_learn/loss/huber.hpp>
#include <cognitive_learn/loss/kl_divergence.hpp>
#include <cognitive_learn/loss/l1.hpp>
#include <cognitive_learn/loss/mae.hpp>
#include <cognitive_learn/loss/mse.hpp>
#include <cognitive_learn/loss/nll.hpp>
#include <cognitive_learn/loss/sparse_categorical_cross_entropy.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_learn/optimizer/is_optimizer.hpp>
#include <cognitive_learn/optimizer/rmsprop.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "check.hpp"

namespace c = cognitive;
namespace loss = cognitive::learn::loss;
namespace optim = cognitive::learn::optimizer;
constexpr auto cl = c::device::kind::opencl;
using H = c::tensor<float>;
using G = c::tensor<float, cl>;

static_assert(optim::is_optimizer<optim::sgd<float>>);
static_assert(optim::is_optimizer<optim::sgd<float, cl>> && optim::built_on_optimizer_base<optim::sgd<float, cl>>);
static_assert(optim::is_optimizer<optim::adam<float, cl>> && optim::is_optimizer<optim::rmsprop<float, cl>>);

static bool same(const G& gpu, const H& cpu, float tolerance = 1e-4f) {
    const H a = gpu.to_host();
    if (a.shape() != cpu.shape()) return false;
    const H x = a.flatten(), y = cpu.copy().flatten();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float u = x.at({i}), v = y.at({i});
        if (!(u == v || std::abs(u - v) <= tolerance * (1.0f + std::abs(v)))) {
            std::printf("  element %zu: opencl %g, cpu %g\n", i, u, v);
            return false;
        }
    }
    return true;
}

static H host(const c::shape_t& shape, std::vector<float> v) { return H::from_flat(shape, v); }

// Value and gradient (with respect to the first argument) of `f` on both devices, for all reductions.
template<class F>
static void compare_loss(const char* name, const H& x, const H& t, F f) {
    for (const auto how : {loss::reduction::mean, loss::reduction::sum, loss::reduction::none}) {
        H hx = x.copy(); hx.set_requires_grad(true);
        G gx = x.to<cl>(); gx.set_requires_grad(true);
        H hl = f(hx, t, how);
        G gl = f(gx, t.to<cl>(), how);
        CHECK(same(gl, hl.detach()));
        hl.sum().backward();
        gl.sum().backward();
        CHECK(hx.grad().has_value() && gx.grad().has_value());
        if (hx.grad() && gx.grad() && !same(*gx.grad(), *hx.grad())) {
            std::printf("  gradient of %s\n", name);
            CHECK(false);
        }
    }
}

#define LOSS(name, x, t) compare_loss(#name, x, t, [](const auto& a, const auto& b, loss::reduction r) { return loss::name(a, b, r); })

static void test_losses() {
    const H z = host({2, 3}, {0.5f, -1.0f, 2.0f, 1.5f, 0.0f, -0.5f});
    const H p = host({2, 3}, {0.2f, 0.3f, 0.5f, 0.7f, 0.2f, 0.1f});
    const H t = host({2, 3}, {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f});

    LOSS(mse, z, t);
    LOSS(mae, z, t);
    LOSS(l1, z, t);
    LOSS(huber, z, t);
    LOSS(binary_cross_entropy, p, t);
    LOSS(binary_cross_entropy_with_logits, z, t);
    LOSS(categorical_cross_entropy, p, t);
    LOSS(categorical_cross_entropy_with_logits, z, t);
    LOSS(kl_divergence, p, t);
    LOSS(kl_divergence_with_logits, z, p);

    const H other = host({2, 3}, {0.1f, 0.4f, -0.3f, -1.0f, 0.8f, 0.2f});
    const H same_or_not = host({2}, {1.0f, 0.0f});
    const H plus_minus = host({2}, {1.0f, -1.0f});
    for (const bool cosine : {false, true}) {
        const H& target = cosine ? plus_minus : same_or_not;
        H a = z.copy(); a.set_requires_grad(true);
        G ga = z.to<cl>(); ga.set_requires_grad(true);
        H hl = cosine ? loss::cosine_embedding(a, other, target) : loss::contrastive(a, other, target);
        G gl = cosine ? loss::cosine_embedding(ga, other.to<cl>(), target.to<cl>())
                      : loss::contrastive(ga, other.to<cl>(), target.to<cl>());
        CHECK(same(gl, hl.detach()));
        hl.backward(); gl.backward();
        CHECK(same(*ga.grad(), *a.grad()));
    }

    // class indices as targets
    const c::tensor<std::int32_t> labels = c::tensor<std::int32_t>::from_flat({2}, std::vector<std::int32_t>{2, 0});
    H a = z.copy(); a.set_requires_grad(true);
    G ga = z.to<cl>(); ga.set_requires_grad(true);
    H hl = loss::sparse_categorical_cross_entropy_with_logits(a, labels);
    G gl = loss::sparse_categorical_cross_entropy_with_logits(ga, labels.to<cl>());
    CHECK(same(gl, hl.detach()));
    hl.backward(); gl.backward();
    CHECK(same(*ga.grad(), *a.grad()));

    const float inf = std::numeric_limits<float>::infinity();
    const H logp = host({2, 3}, {-inf, -1.0f, -0.5f, -0.2f, -inf, -2.0f});
    CHECK(same(loss::nll(logp.to<cl>(), labels.to<cl>()), loss::nll(logp, labels)));

    bool threw = false;
    try { (void)loss::mse(z.to<cl>(), host({3, 2}, {0, 0, 0, 0, 0, 0}).to<cl>()); }
    catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

// Several steps of least squares on a weight and a bias; the parameters must stay equal on both devices.
template<template<class, c::device::kind> class Opt, class Config, class Setup>
static void compare_optimizer(const char* name, const Config& config, Setup setup) {
    const H x = host({2, 4}, {1.f, -2.f, 0.5f, 3.f, 0.f, 1.f, -1.f, 2.f});
    const H t = host({1, 4}, {2.f, -3.f, 1.f, 4.f});
    H w = host({1, 2}, {0.3f, -0.2f}), b = host({1, 1}, {0.1f});
    G gw = w.to<cl>(), gb = b.to<cl>();
    for (H* p : {&w, &b}) p->set_requires_grad(true);
    for (G* p : {&gw, &gb}) p->set_requires_grad(true);

    Opt<float, c::device::kind::cpu> cpu(config);
    Opt<float, cl> gpu(config);
    setup(cpu); setup(gpu);
    cpu.add_param(w); cpu.add_param(b);
    gpu.add_param(gw); gpu.add_param(gb);

    const G gx = x.to<cl>(), gt = t.to<cl>();
    const auto step = [&](auto& on_cpu, auto& on_gpu) {
        on_cpu.zero_grad(); on_gpu.zero_grad();
        loss::mse(w.matmul(x) + b, t).backward();
        loss::mse(gw.matmul(gx) + gb, gt).backward();
        on_cpu.step(); on_gpu.step();
    };
    for (int i = 0; i < 5; ++i) step(cpu, gpu);
    const bool ok = same(gw.detach(), w.detach()) && same(gb.detach(), b.detach());
    if (!ok) std::printf("  optimizer %s\n", name);
    CHECK(ok);

    // .copt files move between devices: OpenCL state into a CPU optimizer and back.
    std::stringstream from_gpu(std::ios::in | std::ios::out | std::ios::binary);
    std::stringstream from_cpu(std::ios::in | std::ios::out | std::ios::binary);
    gpu.save(from_gpu);
    cpu.save(from_cpu);
    Opt<float, c::device::kind::cpu> cpu2(config);
    Opt<float, cl> gpu2(config);
    setup(cpu2); setup(gpu2);
    cpu2.add_param(w); cpu2.add_param(b);
    gpu2.add_param(gw); gpu2.add_param(gb);
    cpu2.load(from_gpu);
    gpu2.load(from_cpu);
    for (int i = 0; i < 3; ++i) step(cpu2, gpu2);
    CHECK(same(gw.detach(), w.detach()) && same(gb.detach(), b.detach()));
}

static void test_optimizers() {
    const auto none = [](auto&) {};
    const auto by_norm = [](auto& o) { o.set_grad_clip_norm(0.5f); };
    const auto by_value = [](auto& o) { o.set_grad_clip_value(0.25f); };

    compare_optimizer<optim::sgd>("sgd", optim::sgd_config<float>{0.05f}, none);
    compare_optimizer<optim::sgd>("sgd momentum", optim::sgd_config<float>{0.05f, 0.9f, 0.01f}, none);
    compare_optimizer<optim::sgd>("sgd nesterov", optim::sgd_config<float>{0.05f, 0.9f, 0.0f, true}, none);
    compare_optimizer<optim::sgd>("sgd clip norm", optim::sgd_config<float>{0.05f}, by_norm);
    compare_optimizer<optim::sgd>("sgd clip value", optim::sgd_config<float>{0.05f}, by_value);
    compare_optimizer<optim::adam>("adam", optim::adam_config<float>{0.05f}, none);
    compare_optimizer<optim::adam>("adamw", optim::adam_config<float>{0.05f, 0.9f, 0.999f, 1e-8f, 0.1f}, by_norm);
    compare_optimizer<optim::rmsprop>("rmsprop", optim::rmsprop_config<float>{0.01f, 0.99f, 1e-8f, 0.01f}, none);
}

// Bad values: refused when device checks are on, NaN when they are off.
template<class F>
static void expect_bad(F loss_of_bad_target) {
    if constexpr (cognitive::learn::config::device_checks) {
        bool threw = false;
        try { (void)loss_of_bad_target(); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    } else {
        CHECK(std::isnan(loss_of_bad_target().item()));
    }
}

static void test_bad_values() {
    const G z = host({2, 3}, {0.5f, -1.0f, 2.0f, 1.5f, 0.0f, -0.5f}).to<cl>();
    for (const std::int32_t bad : {3, -1}) {
        const auto labels = c::tensor<std::int32_t>::from_flat({2}, std::vector<std::int32_t>{0, bad}).to<cl>();
        expect_bad([&] { return loss::sparse_categorical_cross_entropy_with_logits(z, labels); });
        expect_bad([&] { return loss::nll(z, labels); });
    }
    const G fraction = host({2}, {0.0f, 1.5f}).to<cl>();
    expect_bad([&] { return loss::nll(z, fraction); });
    const G target = host({2}, {1.0f, 0.5f}).to<cl>();
    expect_bad([&] { return loss::contrastive(z, z, target); });
    expect_bad([&] { return loss::cosine_embedding(z, z, target); });

    // float and narrow class indices, and more classes than the index type can count
    const H logits = H::zeros({1, 200});
    const auto narrow = c::tensor<std::int8_t>::from_flat({1}, std::vector<std::int8_t>{100});
    CHECK(same(loss::sparse_categorical_cross_entropy_with_logits(logits.to<cl>(), narrow.to<cl>()),
               loss::sparse_categorical_cross_entropy_with_logits(logits, narrow)));
    const H labels = host({2}, {2.0f, 0.0f});
    CHECK(same(loss::nll(z, labels.to<cl>()), loss::nll(z.to_host(), labels)));

    // norm clipping when there is nothing to clip, and when every gradient is zero
    G w = G::zeros({2}); w.set_requires_grad(true);
    optim::sgd<float, cl> opt(optim::sgd_config<float>{1.0f});
    opt.set_grad_clip_norm(1.0f);
    opt.add_param(w);
    (w * w).sum().backward();
    opt.step();
    CHECK(same(w.detach(), host({2}, {0.0f, 0.0f})));
}

// A full training loop that never leaves the device, except to read the loss.
static void test_training() {
    const G x = host({2, 6}, {1.f, 2.f, 1.5f, -1.f, -2.f, -1.5f, 1.f, 1.5f, 2.f, -1.f, -1.5f, -2.f}).to<cl>();
    const G t = host({2, 6}, {1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1}).to<cl>();
    G w = G::zeros({2, 2}), b = G::zeros({2, 1});
    w.set_requires_grad(true); b.set_requires_grad(true);
    optim::adam<float, cl> opt(optim::adam_config<float>{0.1f});
    opt.add_param(w); opt.add_param(b);

    float first = 0, last = 0;
    for (int i = 0; i < 50; ++i) {
        opt.zero_grad();
        G l = loss::categorical_cross_entropy_with_logits(w.matmul(x) + b, t, loss::reduction::mean, 0);
        l.backward();
        opt.step();
        last = l.item();
        if (i == 0) first = last;
    }
    CHECK(last < 0.1f && last < first);
}

int main() {
    try { (void)G::zeros({1}); }
    catch (const std::exception& e) { std::printf("no OpenCL device, skipped: %s\n", e.what()); return 77; }
    test_losses();
    test_optimizers();
    test_bad_values();
    test_training();
    return test::exit_code();
}
